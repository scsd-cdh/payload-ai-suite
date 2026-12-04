"""Resnet50 base model, 3 classes (fire / smoke / neither). First layers removed

Features:
- train
- validate
- export to onnx
- predict with an exported onnx model
- mixed resolution operations for resolution-agnostic training

TODO:
- optimize
- more data!

"""

import os
import json
import tensorflow as tf
import keras
import preprocess as preprocess
import tf2onnx
import onnx
import numpy as np
import onnxruntime as rt
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import logging
from mlops import GCSHandler
from metrics import ModelEvaluator
from paths import resolve_path, get_model_path
from mixed_res_config import DEFAULT_MIXED_RES_CONFIG
import experiment_tracker
import splits

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Model output order: softmax index i is the probability of CLASS_NAMES[i].
CLASS_NAMES = ["fire", "smoke", "neither"]

# Where each class comes from: (labeled subfolder, include glob, exclude globs, class).
# labeled/yes holds both fire images and smoke_* images; labeled/no holds
# no-fire images, including haze_* (hazy but no smoke), which are all 'neither'.
DATA_SOURCES = [
    ("labeled/yes", None, ["smoke_*", "haze_*"], "fire"),
    ("labeled/yes", "smoke_*", None, "smoke"),
    ("labeled/no", None, None, "neither"),
]

# Learning rates: the head trains at HEAD_LEARNING_RATE; fine-tuning the pretrained
# block uses a 10x smaller rate so the ImageNet features are adjusted, not overwritten.
HEAD_LEARNING_RATE = 1e-4
FINE_TUNE_LEARNING_RATE = 1e-5
# Last ResNet50 block; its layers are named conv5_block1_..., conv5_block2_..., etc.
FINE_TUNE_BLOCK = "conv5_"

# Data split fractions (train gets the rest, 70%). The test set is held out and only
# used for the final evaluation; validation drives early stopping and fine-tuning.
VAL_SIZE = 0.15
TEST_SIZE = 0.15
# A stratified 3-way split needs a few images of every class in each part
MIN_IMAGES_PER_CLASS = 5

def train(validate=True, epochs=50, use_nir=False, use_gcs=False,
          use_mixed_res=False, mixed_res_config=None, fusion_technique='enhanced_red',
          fusion_alpha=0.5, degrade_gsd=False, use_class_weights=False, seed=42,
          fine_tune=False, fine_tune_epochs=10, split_file=splits.DEFAULT_SPLIT_FILE,
          resplit=False, random_split=False):
    """
    Train a CNN ResNet50 model to classify images as fire, smoke or neither.

    Args:
        validate (bool): Whether to validate the model after training.
        epochs (int): Number of epochs to train the model.
        use_nir (bool): Whether to use NIR channel.
        use_gcs (bool): Whether to stream data from GCS.
        use_mixed_res (bool): Whether to apply mixed resolution operations during training.
        mixed_res_config (dict): Configuration for mixed resolution operations.
        fusion_technique (str): RGB-NIR fusion technique ('enhanced_red', 'hsv', 'none').
        fusion_alpha (float): Alpha parameter for enhanced_red fusion.
        degrade_gsd (bool): Whether to degrade imagery to CubeSat GSD (~85m from 10m).
        use_class_weights (bool): Whether to use balanced class weights during training.
        seed (int): Seed for training randomness (weight init, shuffling, augmentation),
            so the same settings reproduce the same model. It does not change the
            train/validation/test split, so every run is tested on the same images.
        fine_tune (bool): After training the head, unfreeze the last ResNet50 block
            (conv5) and keep training at a lower learning rate. The fine-tuned weights
            are only kept if they improve validation loss.
        fine_tune_epochs (int): Maximum number of epochs for the fine-tuning phase.
        split_file (str): JSON file holding the frozen train/validation/test split,
            relative to the project root. Created on the first run (see splits.py).
        resplit (bool): Rebuild split_file from the current data.
        random_split (bool): Use the old random split instead (not grouped by
            place, not saved), e.g. to compare with runs made before splits.py.

    Returns:
        str: Experiment ID for this training run
    """
    # Generate experiment ID
    experiment_id = experiment_tracker.generate_experiment_id()
    logger.info(f"Starting training experiment: {experiment_id} (seed={seed})")

    # Seeds Python, NumPy and TensorFlow; op determinism makes TF results repeatable
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()

    X = []
    y = []
    sources = []  # file path of each image, used for the per-group report

    # Use default config if none provided
    if use_mixed_res and mixed_res_config is None:
        mixed_res_config = DEFAULT_MIXED_RES_CONFIG

    try:
        # Stream images from GCS, or use local files
        gcs = GCSHandler() if use_gcs else None

        for subdir, pattern, exclude, label in DATA_SOURCES:
            path = subdir if use_gcs else resolve_path(f"data/{subdir}")
            X, y = preprocess.populate(X, y, path, label, use_nir=use_nir,
                          gcs_handler=gcs,
                          use_mixed_res=use_mixed_res,
                          mixed_res_config=mixed_res_config,
                          fusion_technique=fusion_technique,
                          fusion_alpha=fusion_alpha,
                          degrade_gsd=degrade_gsd,
                          pattern=pattern, exclude=exclude,
                          sources=sources)

    except Exception as e:
        if use_gcs:
            logger.error(f"Failed to load data from GCS: {str(e)}")
        raise

    num_classes = len(CLASS_NAMES)
    class_counts = {name: y.count(name) for name in CLASS_NAMES}
    logger.info(f"Images per class: {class_counts}")
    missing = [name for name, count in class_counts.items() if count < MIN_IMAGES_PER_CLASS]
    if missing:
        raise ValueError(f"Not enough training images for class(es) {missing} "
                         f"(need at least {MIN_IMAGES_PER_CLASS} each to split into "
                         f"train/validation/test, got {class_counts})")

    # Explicit label -> index mapping so output order always matches CLASS_NAMES
    y = np.array([CLASS_NAMES.index(label) for label in y])
    X = np.array(X)

    # Three-way split:
    #   train      - fits the model
    #   validation - early stopping, learning-rate drops and the keep/revert
    #                fine-tuning decision
    #   test       - only touched once at the end, so its score is unbiased
    if random_split:
        # Old behaviour: stratified random split with a fixed seed
        X_rest, X_test, y_rest, y_test, sources_rest, sources_test = train_test_split(
            X, y, sources, test_size=TEST_SIZE, random_state=42, stratify=y)
        X_train, X_val, y_train, y_val = train_test_split(
            X_rest, y_rest, test_size=VAL_SIZE / (1 - TEST_SIZE), random_state=42, stratify=y_rest)
    else:
        # Each place stays in one pile, and the split is saved and reused
        fractions = {"train": round(1 - VAL_SIZE - TEST_SIZE, 2), "val": VAL_SIZE, "test": TEST_SIZE}
        piles = np.array(splits.load_or_create(
            sources, [CLASS_NAMES[i] for i in y], resolve_path(split_file),
            fractions, resplit=resplit))
        for pile in splits.PILES:
            if not (piles == pile).any():
                raise ValueError(f"The {pile} pile is empty; check {split_file}")
        X_train, y_train = X[piles == "train"], y[piles == "train"]
        X_val, y_val = X[piles == "val"], y[piles == "val"]
        X_test, y_test = X[piles == "test"], y[piles == "test"]
        sources_test = [s for s, pile in zip(sources, piles) if pile == "test"]
    logger.info(f"Split: {len(X_train)} train / {len(X_val)} validation / {len(X_test)} test")

    # Compute balanced class weights
    class_weights_array = compute_class_weight(
        class_weight='balanced',
        classes=np.arange(num_classes),
        y=y_train
    )

    y_train = tf.keras.utils.to_categorical(y_train, num_classes=num_classes)
    y_val = tf.keras.utils.to_categorical(y_val, num_classes=num_classes)
    y_test = tf.keras.utils.to_categorical(y_test, num_classes=num_classes)

    class_weights = {i: weight for i, weight in enumerate(class_weights_array)}
    logger.info(f"Computed class weights: {class_weights}")

    input_channels = 4 if use_nir else 3
    input_shape = (224, 224, input_channels)

    weights = 'imagenet' if input_channels == 3 else None

    resnet50 = tf.keras.applications.resnet.ResNet50(
        weights=weights,
        include_top=False,
        input_shape=input_shape
    )

    # Freeze the whole pretrained backbone so only the new head is trained first.
    # With fine_tune=True the last block is unfrozen afterwards (see below).
    for layer in resnet50.layers:
        layer.trainable = False

    for (i, layer) in enumerate(resnet50.layers):
        logger.info(f"{i} {layer.__class__.__name__} {layer.trainable}")

    def create_top(bottom_model, num_classes):
        top_model = bottom_model.output
        top_model = keras.layers.GlobalAveragePooling2D()(top_model)
        top_model = keras.layers.Dense(1024, activation='relu')(top_model)
        top_model = keras.layers.Dropout(0.2)(top_model)
        top_model = keras.layers.Dense(1024, activation='relu')(top_model)
        top_model = keras.layers.Dense(512, activation='relu')(top_model)
        output = keras.layers.Dense(num_classes, activation='softmax')(top_model)
        return output

    head = create_top(resnet50, num_classes)
    model = keras.models.Model(inputs=resnet50.input, outputs=head)

    model.summary(print_fn=logger.info)

    def compile_model(learning_rate):
        # Called again for fine-tuning: Keras needs a recompile after trainable changes
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy'] + [
                metric(class_id=i, name=f"{metric_name}_{name}")
                for i, name in enumerate(CLASS_NAMES) if name != "neither"
                for metric, metric_name in ((tf.keras.metrics.Precision, "precision"),
                                            (tf.keras.metrics.Recall, "recall"))
            ]
        )

    compile_model(HEAD_LEARNING_RATE)

    checkpoint_path = "training_checkpoints/multiclass/cp.weights.h5"
    checkpoint_dir = os.path.dirname(checkpoint_path)

    latest = tf.train.latest_checkpoint(checkpoint_dir)
    if latest:
        model.load_weights(latest)
        logger.info("Loaded weights from checkpoint.")

    # Create a callback that saves the model's weights
    cp_callback = tf.keras.callbacks.ModelCheckpoint(filepath=checkpoint_path,
                                                     save_weights_only=True,
                                                     verbose=1)

    def make_callbacks():
        # Fresh instances per phase: these callbacks keep internal state
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )
        return [cp_callback, early_stopping, reduce_lr]

    # Phase 1: train the new head on top of the frozen backbone
    history = model.fit(X_train, y_train,
                        epochs=epochs,
                        validation_data=(X_val, y_val),
                        verbose=1,
                        initial_epoch=0,
                        shuffle=True,
                        class_weight=class_weights if use_class_weights else None,
                        callbacks=make_callbacks())

    accuracy = history.history['accuracy']
    val_accuracy = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    head_epochs = len(accuracy)

    fine_tune_info = {"enabled": fine_tune}
    if fine_tune:
        # Phase 2: unfreeze the last ResNet block and train it gently.
        # BatchNorm layers stay frozen so their statistics aren't wrecked by small batches.
        best_head_val_loss = min(val_loss)
        head_weights = model.get_weights()  # best phase-1 weights (restored by early stopping)

        unfrozen = 0
        for layer in resnet50.layers:
            if (layer.name.startswith(FINE_TUNE_BLOCK)
                    and not isinstance(layer, keras.layers.BatchNormalization)):
                layer.trainable = True
                unfrozen += 1
        logger.info(f"Fine-tuning: unfroze {unfrozen} layers in {FINE_TUNE_BLOCK} "
                    f"(lr={FINE_TUNE_LEARNING_RATE}, up to {fine_tune_epochs} epochs)")

        compile_model(FINE_TUNE_LEARNING_RATE)
        ft_history = model.fit(X_train, y_train,
                               epochs=head_epochs + fine_tune_epochs,
                               validation_data=(X_val, y_val),
                               verbose=1,
                               initial_epoch=head_epochs,
                               shuffle=True,
                               class_weight=class_weights if use_class_weights else None,
                               callbacks=make_callbacks())

        accuracy += ft_history.history['accuracy']
        val_accuracy += ft_history.history['val_accuracy']
        loss += ft_history.history['loss']
        val_loss += ft_history.history['val_loss']

        best_ft_val_loss = min(ft_history.history['val_loss'])
        kept = best_ft_val_loss < best_head_val_loss
        if kept:
            logger.info(f"Fine-tuning improved val_loss {best_head_val_loss:.4f} -> "
                        f"{best_ft_val_loss:.4f}; keeping fine-tuned weights")
        else:
            model.set_weights(head_weights)
            logger.info(f"Fine-tuning did not improve val_loss ({best_ft_val_loss:.4f} vs "
                        f"{best_head_val_loss:.4f}); reverted to the head-only weights")

        fine_tune_info.update({
            "block": FINE_TUNE_BLOCK,
            "unfrozen_layers": unfrozen,
            "learning_rate": FINE_TUNE_LEARNING_RATE,
            "max_epochs": fine_tune_epochs,
            "epochs_run": len(ft_history.history['val_loss']),
            "best_head_val_loss": float(best_head_val_loss),
            "best_fine_tune_val_loss": float(best_ft_val_loss),
            "kept": kept,
        })

    if validate:
        evaluation_results = model.evaluate(X_test, y_test)
        test_loss = evaluation_results[0]
        test_accuracy = evaluation_results[1]
        logger.info(f'Test accuracy: {test_accuracy:.4f}')
        epochs_range = range(len(accuracy))
        plt.plot(epochs_range, accuracy, 'r', label='Training accuracy')
        plt.plot(epochs_range, val_accuracy, 'b', label='Validation accuracy')
        if fine_tune:
            plt.axvline(head_epochs - 0.5, color='gray', linestyle='--', label='Fine-tuning starts')
        plt.title('Training and validation accuracy')
        plt.legend(loc=0)

        exp_dir = experiment_tracker.create_experiment_directory(experiment_id)
        plot_filename = os.path.join(exp_dir, "training_plot.png")
        plt.savefig(plot_filename)
        # plt.close()

        model_filename = os.path.join(exp_dir, f"model_{experiment_id}.onnx")
        export_to_onnx(model, model_filename)

        evaluator = ModelEvaluator(experiment_id, exp_dir)


        evaluation_metrics = evaluator.evaluate_and_save_all(
            X_test, y_test, model, sources=sources_test, class_names=CLASS_NAMES)

        experiment_tracker.save_experiment_config(
            experiment_id,
            {
                "class_names": CLASS_NAMES,
                "band_order": preprocess.BAND_ORDER,
                "use_nir": use_nir,
                "dataset": {"total_samples": len(X), "train_samples": len(X_train), "val_samples": len(X_val), "test_samples": len(X_test), "class_counts": class_counts, "source": "gcs" if use_gcs else "local"},
                "mixed_resolution": {"enabled": use_mixed_res, **(mixed_res_config if use_mixed_res else {})},
                "rgb_nir_fusion": {"technique": fusion_technique, "alpha": fusion_alpha},
                "gsd_degradation": degrade_gsd,
                "normalization": "dyn_zscore"
            },
            {
                "base_model": resnet50.__class__.__name__,
                "input_shape": list(model.input_shape[1:]),
                "pretrained_weights": weights
            },
            {
                "epochs": len(accuracy),
                "optimizer": model.optimizer.__class__.__name__.lower(),
                "loss": model.loss,
                "split": {"train": round(1 - VAL_SIZE - TEST_SIZE, 2), "val": VAL_SIZE, "test": TEST_SIZE,
                          "method": "random" if random_split else "by_place_frozen",
                          "split_file": None if random_split else split_file},
                "seed": seed,
                "head_learning_rate": HEAD_LEARNING_RATE,
                "fine_tune": fine_tune_info
            }
        )

        experiment_tracker.save_experiment_results(
            experiment_id,
            {
                "final_train_accuracy": float(accuracy[-1]),
                "final_val_accuracy": float(val_accuracy[-1]),
                "final_train_loss": float(loss[-1]),
                "final_val_loss": float(val_loss[-1]),
                "best_val_accuracy": float(max(val_accuracy)),
                "best_val_accuracy_epoch": int(val_accuracy.index(max(val_accuracy))),
                "test_accuracy": float(test_accuracy),
                "test_loss": float(test_loss)
            },
            model_filename,
            plot_filename,
            evaluation_metrics
        )

        logger.info(f"Experiment {experiment_id} saved to {exp_dir}")


    return experiment_id

def export_to_onnx(model, filename=None):
    """
    Export the trained model to ONNX format.

    Args:
        model (tf.keras.Model): The trained Keras model to be exported.
        filename (str): Path to save the ONNX model. If None, uses default path.

    Returns:
        None
    """
    if filename is None:
        filename = get_model_path('zetane.onnx')

    input_signature = [
        tf.TensorSpec(
            shape=model.input_shape,
            dtype=tf.float32,
            name='input'
        )
    ]
    onnx_model, _ = tf2onnx.convert.from_keras(
        model,
        input_signature=input_signature,
        opset=13
    )
    onnx.save(onnx_model, filename)

def run_inference(onnx_model=None, data_target=None):
    if onnx_model is None:
        onnx_model = get_model_path('zetane.onnx')
    if data_target is None:
        logger.error("Please provide a test target")
        
        return None
    session = rt.InferenceSession(onnx_model, providers=rt.get_available_providers())
    input_name = session.get_inputs()[0].name
    prediction_onnx = session.run(None, {input_name: data_target.astype(np.float32)})[0]
    logger.info(f"Prediction: {prediction_onnx}")
    return prediction_onnx
  
  

def _load_experiment_config(onnx_model):
    """Read the config.json saved next to an exported model, if there is one."""
    config_path = os.path.join(os.path.dirname(os.path.abspath(onnx_model)), "config.json")
    if not os.path.exists(config_path):
        return {}
    with open(config_path, "r") as f:
        return json.load(f)


def predict(image_path, onnx_model, fusion_technique='enhanced_red', fusion_alpha=0.5):
    """
    Classify one image, or every image in a directory, as fire, smoke or neither.

    Uses the same preprocessing as training (preprocess.prepare_for_model). The
    fusion settings and class names are read from the experiment's config.json
    next to the model when available; otherwise the arguments and CLASS_NAMES
    are used. NIR mode is inferred from the model's input channel count.

    Args:
        image_path (str): Image file or directory of images.
        onnx_model (str): Path to the exported ONNX model.
        fusion_technique (str): Fallback RGB-NIR fusion technique.
        fusion_alpha (float): Fallback alpha for enhanced_red fusion.

    Returns:
        list[dict]: One result per image with path, predicted class, its
        confidence and the probability of every class.
    """
    if os.path.isdir(image_path):
        paths = sorted(
            os.path.join(image_path, f) for f in os.listdir(image_path)
            if preprocess.is_image_file(f)
        )
    else:
        paths = [image_path]

    config = _load_experiment_config(onnx_model)
    preprocessing_config = config.get("preprocessing", {})
    fusion = preprocessing_config.get("rgb_nir_fusion", {})
    fusion_technique = fusion.get("technique", fusion_technique)
    fusion_alpha = fusion.get("alpha", fusion_alpha)
    class_names = preprocessing_config.get("class_names", CLASS_NAMES)
    if config and preprocessing_config.get("band_order") != preprocess.BAND_ORDER:
        logger.warning("This model was trained before the 4-band channel-order fix "
                       "(no matching band_order in its config.json), so its results on "
                       "4-band images are unreliable. Retrain it.")

    session = rt.InferenceSession(onnx_model, providers=rt.get_available_providers())
    model_input = session.get_inputs()[0]
    use_nir = model_input.shape[-1] == 4

    results = []
    for path in paths:
        img = preprocess.read_image(path)
        if img is None:
            logger.warning(f"Could not read {path}, skipping...")
            continue
        try:
            img = preprocess.prepare_for_model(img, use_nir=use_nir,
                                               fusion_technique=fusion_technique,
                                               fusion_alpha=fusion_alpha,
                                               source=path)
        except ValueError as e:
            # e.g. an RGB-only image given to a 4-band model: skip it, keep the rest
            logger.warning(f"{e}, skipping...")
            continue
        batch = np.expand_dims(img, axis=0).astype(np.float32)

        probabilities = session.run(None, {model_input.name: batch})[0][0]
        best = int(np.argmax(probabilities))
        result = {
            "path": path,
            "prediction": class_names[best],
            "confidence": float(probabilities[best]),
            "probabilities": {name: float(p) for name, p in zip(class_names, probabilities)},
        }
        logger.info(f"{path}: {result['prediction']} ({result['confidence']:.3f})")
        results.append(result)

    return results
