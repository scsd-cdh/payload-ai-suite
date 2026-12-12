"""Run an exported ONNX model on image files, without TensorFlow.

- predict(): classify one image or a folder (--predict).
- evaluate_folder(): score a model on a labeled folder it was not trained on
  (--evaluate), e.g. the old smoke/haze dataset as an outside test set once
  training uses the comparable Sentinel-2 dataset.
"""
import json
import logging
import os
from datetime import datetime

import numpy as np
import onnxruntime as rt
from sklearn.metrics import confusion_matrix, f1_score

import preprocess
from classes import CLASSES
from labeled_data import list_labeled_images
from metrics import ModelEvaluator

logger = logging.getLogger(__name__)


def load_experiment_config(onnx_model):
    """Read the config.json saved next to an exported model, if there is one."""
    config_path = os.path.join(os.path.dirname(os.path.abspath(onnx_model)), "config.json")
    if not os.path.exists(config_path):
        return {}
    with open(config_path, "r") as f:
        return json.load(f)


class OnnxClassifier:
    """An exported model plus the preprocessing settings it was trained with.

    The fusion settings and class names are read from the experiment's
    config.json next to the model when available; otherwise the arguments and
    classes.CLASSES are used. NIR mode is inferred from the model's input
    channel count.
    """

    def __init__(self, onnx_model, fusion_technique='enhanced_red', fusion_alpha=0.5):
        config = load_experiment_config(onnx_model)
        preprocessing_config = config.get("preprocessing", {})
        fusion = preprocessing_config.get("rgb_nir_fusion", {})
        self.fusion_technique = fusion.get("technique", fusion_technique)
        self.fusion_alpha = fusion.get("alpha", fusion_alpha)
        self.class_names = list(preprocessing_config.get("class_names", CLASSES))
        if config and preprocessing_config.get("band_order") != preprocess.BAND_ORDER:
            logger.warning("This model was trained before the 4-band channel-order fix "
                           "(no matching band_order in its config.json), so its results on "
                           "4-band images are unreliable. Retrain it.")

        self.session = rt.InferenceSession(onnx_model, providers=rt.get_available_providers())
        self.model_input = self.session.get_inputs()[0]
        self.use_nir = self.model_input.shape[-1] == 4

    def classify(self, path):
        """Classify one image file. Returns a result dict, or None if the image is skipped."""
        img = preprocess.read_image(path)
        if img is None:
            logger.warning(f"Could not read {path}, skipping...")
            return None
        try:
            img = preprocess.prepare_for_model(img, use_nir=self.use_nir,
                                               fusion_technique=self.fusion_technique,
                                               fusion_alpha=self.fusion_alpha,
                                               source=path)
        except ValueError as e:
            # e.g. an RGB-only image given to a 4-band model: skip it, keep the rest
            logger.warning(f"{e}, skipping...")
            return None
        batch = np.expand_dims(img, axis=0).astype(np.float32)

        probabilities = self.session.run(None, {self.model_input.name: batch})[0][0]
        best = int(np.argmax(probabilities))
        return {
            "path": path,
            "prediction": self.class_names[best],
            "confidence": float(probabilities[best]),
            "probabilities": {name: float(p) for name, p in zip(self.class_names, probabilities)},
        }


def predict(image_path, onnx_model, fusion_technique='enhanced_red', fusion_alpha=0.5):
    """
    Classify one image, or every image in a directory, as fire, smoke or neither.

    Uses the same preprocessing as training (preprocess.prepare_for_model).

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

    classifier = OnnxClassifier(onnx_model, fusion_technique, fusion_alpha)
    results = []
    for path in paths:
        result = classifier.classify(path)
        if result is not None:
            logger.info(f"{path}: {result['prediction']} ({result['confidence']:.3f})")
            results.append(result)
    return results


def evaluate_folder(labeled_dir, onnx_model, output_path=None):
    """Score a model on a labeled folder (yes/ and no/, labelled as in training).

    Args:
        labeled_dir (str): Folder with yes/ and no/ subfolders.
        onnx_model (str): Path to the exported ONNX model.
        output_path (str): Where to save the JSON report; defaults to
            external_eval_<folder>_<time>.json next to the model.

    Returns:
        dict: Images scored and skipped, confusion matrix, per-class recall and
        precision, macro-F1 over the classes present, and per-group results.
    """
    classifier = OnnxClassifier(onnx_model)
    names = classifier.class_names
    rows = []
    skipped = 0
    for path, label in list_labeled_images(labeled_dir):
        result = classifier.classify(path)
        if result is None:
            skipped += 1
        else:
            rows.append((path, names.index(label), [result["probabilities"][n] for n in names]))
    if not rows:
        raise ValueError(f"No image of {labeled_dir} could be scored")

    sources = [r[0] for r in rows]
    y_true = np.array([r[1] for r in rows])
    probabilities = np.array([r[2] for r in rows])
    y_pred = probabilities.argmax(axis=1)
    present = sorted(set(y_true))

    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(names))))
    per_class = {}
    for i, name in enumerate(names):
        if i not in present:
            continue
        predicted = matrix[:, i].sum()
        per_class[name] = {
            "count": int(matrix[i].sum()),
            "recall": round(float(matrix[i, i] / matrix[i].sum()), 3),
            "precision": round(float(matrix[i, i] / predicted), 3) if predicted else None,
        }

    evaluator = ModelEvaluator("external", os.path.dirname(os.path.abspath(onnx_model)))
    report = {
        "labeled_dir": labeled_dir,
        "onnx_model": onnx_model,
        "created": datetime.now().isoformat(timespec="seconds"),
        "images": len(rows),
        "skipped": skipped,
        "class_names": names,
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class,
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=present, average="macro",
                                         zero_division=0)), 3),
        "per_group": evaluator.generate_group_report(
            np.eye(len(names))[y_true], probabilities, sources, names),
    }

    if output_path is None:
        folder = os.path.basename(os.path.normpath(labeled_dir))
        output_path = os.path.join(os.path.dirname(os.path.abspath(onnx_model)),
                                   f"external_eval_{folder}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"External evaluation saved to {output_path}")
    return report
