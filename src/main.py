"""CLI entry point for tools suite access. As needed, add appropriate argument options as the project grows.
"""
import argparse
import logging
import model
import inference
import cloud as cloud
from fetch import (
    nasa_firms_api,
    setup_auth,
    batch_data_downloader_selenium,
    retrieve_eonet_cross_reference,
    copernicus_query,
    convert_sen2fire_labeled
)
from postprocess import (
    test_ccds
)

# Set up logging
# force=True: importing mlops can configure the root logger at WARNING level first
# (it calls logging.warning when no Gemini key is set), which would hide all INFO logs.
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    force=True)
logger = logging.getLogger(__name__)

if __name__ == "__main__":
    """
    Parses command-line arguments and executes the appropriate functionality.

    This script serves as the entry point for the Payload AI Software Suite. It
    allows users to run a model or execute specific data-fetching functions.

    Command-line Arguments:
        --run-model: Run the model.
        --nasa-firms: Fetch data from NASA FIRMS API.
        --setup-auth: Set up OAuth2 authentication for Copernicus.
        --batch-download: Download images using Selenium.
        --eonet-crossref: Fetch wildfire data from the EONET API.
        --copernicus-query: Query remote satellite data from Copernicus.
        --coordinates: Specify coordinates for the query in the format: LON LAT.
        --time-range: Time range for the query in the format: FROM TO
                      (e.g., '2023-01-01T00:00:00Z 2023-01-03T23:59:59Z').
        --cloud-mask: Export OmniCloudMask models to ONNX and test on labeled data.
        --predict: Classify an image or directory as fire/smoke/neither with an exported ONNX model (--onnx-model).

    Raises:
        SystemExit: If invalid arguments are provided.
    """
    parser = argparse.ArgumentParser(
        prog='Payload AI Software Suite',
        description='Remote sensing mission core tools for wildfire and smoke image classification and data retrieval'
    )
    parser.add_argument('--run-model', required=False, action='store_true', help="Run the model")
    parser.add_argument('--nasa-firms', required=False, action='store_true', help="Fetch data from NASA FIRMS API")
    parser.add_argument('--setup-auth', required=False, action='store_true', help="Set up OAuth2 authentication for Copernicus")
    parser.add_argument('--batch-download', required=False, action='store_true', help="Download images using Selenium")
    parser.add_argument('--eonet-crossref', required=False, action='store_true', help="Fetch wildfire data from the EONET API")
    parser.add_argument('--copernicus-query', required=False, action='store_true', help="Query Sentinel data from Copernicus")
    parser.add_argument('--coordinates', required=False, nargs=2, type=float, metavar=('LON', 'LAT'),
                        help="Specify coordinates for the query in the format: LON LAT")
    parser.add_argument('--time-range', required=False, nargs=2, metavar=('FROM', 'TO'),
                        help="Time range for the query in the format: FROM TO (e.g., '2023-01-01T00:00:00Z 2023-01-03T23:59:59Z')")
    parser.add_argument('--use-nir', required=False, action='store_true', help="Enable 4-channel RGB-NIR input")
    parser.add_argument('--multimodal-qc', required=False, action='store_true', help="Run multimodal quality control check")
    parser.add_argument('--qc-path', required=False, type=str, help="Path to folder for QC processing (e.g., 'sen2fire/to_qc' or 'eonet_fire_events/to_process')")
    parser.add_argument('--use-gcs', required=False, action='store_true', help="Stream training data from Google Cloud Storage")
    parser.add_argument('--process-sen2fire', required=False, action='store_true', help="Convert Sen2Fire dataset to a state to be processed by the pipeline.")
    parser.add_argument('--cloud-mask', required=False, action='store_true', help="Export OmniCloudMask models to ONNX and test on labeled data")
    parser.add_argument('--upload-labeled', required=False, action='store_true', help="Upload labeled data to GCS after running cleanup")
    parser.add_argument('--download-labeled', required=False, action='store_true', help="Download labeled data from GCS to local filesystem")
    parser.add_argument('--use-mixed-res', required=False, action='store_true', help="Enable mixed resolution operations during training")
    parser.add_argument('--epochs', required=False, type=int, default=12, help="Number of epochs for training")
    parser.add_argument('--fusion-technique', required=False, type=str, default='enhanced_red', choices=['enhanced_red', 'hsv', 'none'], help="RGB-NIR fusion technique")
    parser.add_argument('--fusion-alpha', required=False, type=float, default=0.5, help="Alpha parameter for enhanced_red fusion (0-1)")
    parser.add_argument('--degrade-gsd', required=False, action='store_true', help="Degrade imagery to CubeSat GSD (~85m from 10m Sentinel-2)")
    parser.add_argument('--use-class-weights', required=False, action='store_true', help="Use balanced class weights during training")
    parser.add_argument('--seed', required=False, type=int, default=42, help="Random seed for training, so runs are repeatable (default: 42)")
    parser.add_argument('--fine-tune', required=False, action='store_true', help="After training the head, also fine-tune the last ResNet50 block (conv5)")
    parser.add_argument('--fine-tune-epochs', required=False, type=int, default=10, help="Maximum epochs for the --fine-tune phase (default: 10)")
    parser.add_argument('--split-file', required=False, type=str, default='splits.json',
                        help="File recording which image is in train/validation/test; created on the first run, then reused (default: splits.json)")
    parser.add_argument('--resplit', required=False, action='store_true', help="Rebuild --split-file from the current data")
    parser.add_argument('--random-split', required=False, action='store_true',
                        help="Use the old random split (not grouped by place, not saved), e.g. to compare with older runs")
    parser.add_argument('--labeled-dir', required=False, type=str, default='data/labeled',
                        help="Folder with yes/ and no/ to train on or audit, relative to the project root (default: data/labeled)")
    parser.add_argument('--audit-dataset', required=False, action='store_true',
                        help="Check --labeled-dir against the reference image format, count classes and test whether the file format alone predicts the class")
    parser.add_argument('--class-target', required=False, type=int, default=150,
                        help="Images wanted per class, reported by --audit-dataset (default: 150)")
    parser.add_argument('--evaluate', required=False, type=str, metavar='DIR',
                        help="Score --onnx-model on a labeled folder (yes/ and no/) it was not trained on")
    parser.add_argument('--time-offset-days', required=False, type=int, default=0,
                        help="With --copernicus-query: move each capture window, e.g. -60 for the same places before the fire (candidate 'neither' tiles)")
    parser.add_argument('--make-previews', required=False, nargs='+', metavar='TILES_DIR',
                        help="Write viewable true-colour previews of downloaded tiles into --preview-dir, with fire/, smoke/ and neither/ folders to sort them into")
    parser.add_argument('--add-labeled', required=False, action='store_true',
                        help="Copy the original tile of every preview sorted in --preview-dir into --labeled-dir; tiles not in the reference format are refused")
    parser.add_argument('--preview-dir', required=False, type=str, default='data/to_label',
                        help="Folder for previews to sort (default: data/to_label)")
    parser.add_argument('--tiles-dir', required=False, nargs='+',
                        default=['data/eonet_fire_events', 'data/firms_fire_events'],
                        help="With --add-labeled: folders holding the original downloaded tiles "
                             "(default: data/eonet_fire_events data/firms_fire_events)")
    parser.add_argument('--labeler', required=False, type=str, default='',
                        help="With --add-labeled: your name, recorded in labels.csv")
    parser.add_argument("--compress-image", required=False, type=str, help="Path to the input .NEF image")
    parser.add_argument('--predict', required=False, type=str, metavar='PATH', help="Classify an image or directory of images as fire/smoke/neither")
    parser.add_argument('--onnx-model', required=False, type=str, help="Path to the ONNX model used by --predict")

    args = parser.parse_args()
    if args.run_model:
        experiment_id = model.train(use_nir=args.use_nir, use_gcs=args.use_gcs,
                                    use_mixed_res=args.use_mixed_res, epochs=args.epochs,
                                    fusion_technique=args.fusion_technique,
                                    fusion_alpha=args.fusion_alpha,
                                    degrade_gsd=args.degrade_gsd,
                                    use_class_weights=args.use_class_weights,
                                    seed=args.seed,
                                    fine_tune=args.fine_tune,
                                    fine_tune_epochs=args.fine_tune_epochs,
                                    split_file=args.split_file,
                                    resplit=args.resplit,
                                    random_split=args.random_split,
                                    labeled_dir=args.labeled_dir)
        print(f"\nTraining complete! Experiment ID: {experiment_id}")
    elif args.predict:
        if not args.onnx_model:
            parser.error("--predict requires --onnx-model")
        results = inference.predict(args.predict, args.onnx_model,
                                fusion_technique=args.fusion_technique,
                                fusion_alpha=args.fusion_alpha)
        print()
        for r in results:
            print(f"{r['path']}: {r['prediction']} ({r['confidence']:.2f})")
        counts = {name: sum(r["prediction"] == name for r in results) for name in model.CLASS_NAMES}
        print(f"\n{len(results)} image(s): " + ", ".join(f"{n} {c}" for n, c in counts.items()))
    elif args.evaluate:
        if not args.onnx_model:
            parser.error("--evaluate requires --onnx-model")
        report = inference.evaluate_folder(args.evaluate, args.onnx_model)
        print(f"\n{report['images']} image(s) scored, {report['skipped']} skipped, "
              f"macro-F1 {report['macro_f1']:.2f}")
        for name, c in report["per_class"].items():
            precision = "n/a" if c["precision"] is None else f"{c['precision']:.0%}"
            print(f"  {name:<8} {c['count']:>4} images  recall {c['recall']:.0%}  precision {precision}")
    elif args.audit_dataset:
        import dataset_audit
        from paths import resolve_path
        dataset_audit.run_audit(resolve_path(args.labeled_dir), class_target=args.class_target)
    elif args.make_previews:
        import labeling
        from paths import resolve_path
        preview_dir = resolve_path(args.preview_dir)
        report = labeling.make_previews([resolve_path(d) for d in args.make_previews], preview_dir)
        print(labeling.format_previews_report(report, preview_dir))
    elif args.add_labeled:
        import os
        import labeling
        from paths import resolve_path
        tiles_dirs = [resolve_path(d) for d in args.tiles_dir if os.path.isdir(resolve_path(d))]
        if not tiles_dirs:
            parser.error(f"none of --tiles-dir {args.tiles_dir} exists")
        labeled_dir = resolve_path(args.labeled_dir)
        report = labeling.add_labeled_tiles(resolve_path(args.preview_dir), tiles_dirs,
                                            labeled_dir, labeler=args.labeler)
        print(labeling.format_add_report(report, labeled_dir))
    elif args.nasa_firms:
        nasa_firms_api()
    elif args.setup_auth:
        setup_auth()
    elif args.batch_download:
        batch_data_downloader_selenium()
    elif args.eonet_crossref:
        retrieve_eonet_cross_reference()
    elif args.copernicus_query:
        copernicus_query(use_gcs=args.use_gcs, time_offset_days=args.time_offset_days)
    elif args.multimodal_qc:
        import mlops
        mlops.run_multimodal_qc(use_gcs=args.use_gcs, input_path=args.qc_path)
    elif args.process_sen2fire:
        convert_sen2fire_labeled(use_nir=args.use_nir)
    elif args.cloud_mask:
        cloud.main()
    elif args.upload_labeled:
        import mlops
        mlops.upload_labeled_to_gcs()
    elif args.download_labeled:
        import mlops
        mlops.download_labeled_from_gcs()
    elif args.compress_image:
        test_ccds(args.compress_image)
    else:
        logger.error("No valid arguments provided. Use -h for help.")
