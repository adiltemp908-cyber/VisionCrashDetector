import argparse
import json
import sys
from collections import Counter

from .storage import configure


def main():
    configure()
    p = argparse.ArgumentParser(prog="python -m crashdetector")
    commands = p.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare", help="Build recording-disjoint dataset partitions")
    prep.add_argument("--reviewed", help="CSV with reviewed footage and external evaluation labels")
    prep.add_argument("--per-class",type=int,help="Use the deterministic CCD pilot subset")
    prep.add_argument("--output",default="data/manifest.json")
    commands.add_parser("prepare-expanded",help="Verify additional dashcam footage and build the expanded manifests")
    fit = commands.add_parser("train", help="Compare candidates and publish the calibrated bundle")
    fit.add_argument("--manifest", default="data/manifest.json")
    fit.add_argument("--output", default="models/detector.pt")
    fit.add_argument("--epochs", type=int, default=3)
    fit.add_argument("--frozen-only", action="store_true")
    temporal = commands.add_parser("train-temporal", help="Fit temporal crash heads on the release dataset")
    temporal.add_argument("--manifest", default="data/release-7500/combined-manifest.json")
    temporal.add_argument("--output", default="models/release-7500-temporal.pt")
    near = commands.add_parser("train-near-miss", help="Train a regional contact and near-miss classifier")
    near.add_argument("--manifest", default="data/release-7500/combined-manifest.json")
    near.add_argument("--baseline", default="models/release-7500-temporal.pt")
    near.add_argument("--output", default="models/release-7500-regional.pt")
    encounter = commands.add_parser("train-encounter",help="Fit clip-level contact, near-miss and vulnerable-road-user classifiers")
    encounter.add_argument("--manifest", default="data/release-7500/combined-manifest.json")
    encounter.add_argument("--baseline", default="models/release-7500-temporal.pt")
    encounter.add_argument("--output", default="models/release-7500-encounter.pt")
    gate = commands.add_parser("fit-encounter-expert",help="Test how much positive and negative CCD evidence to add")
    gate.add_argument("--manifest",default="data/release-7500/combined-manifest.json")
    gate.add_argument("--challenger",default="models/release-7500-encounter.pt")
    gate.add_argument("--baseline",default="models/release-7500-temporal.pt")
    gate.add_argument("--specialist",default="models/detector.pt")
    gate.add_argument("--specialist-manifest",default="data/manifest.json")
    gate.add_argument("--output",default="models/release-7500-encounter-expert.pt")
    long_view = commands.add_parser("train-long-context",help="Compare four-second near-miss verification on development recordings")
    long_view.add_argument("--manifest", default="data/release-7500/combined-manifest.json")
    long_view.add_argument("--regional", default="models/release-7500-regional.pt")
    long_view.add_argument("--baseline", default="models/release-7500-temporal.pt")
    long_view.add_argument("--output", default="models/release-7500-long-context.pt")
    contact = commands.add_parser("train-contact", help="Train window and motion classifiers against the temporal baseline")
    contact.add_argument("--manifest", default="data/release-7500/combined-manifest.json")
    contact.add_argument("--baseline", default="models/release-7500-temporal.pt")
    contact.add_argument("--output", default="models/release-7500-contact.pt")
    sensitive = commands.add_parser("fit-sensitive", help="Compare a CCD specialist for the high-recall setting")
    sensitive.add_argument("--manifest", default="data/release-7500/combined-manifest.json")
    sensitive.add_argument("--contact", default="models/release-7500-contact.pt")
    sensitive.add_argument("--specialist", default="models/detector.pt")
    sensitive.add_argument("--specialist-manifest", default="data/manifest.json")
    sensitive.add_argument("--output", default="models/release-7500-contact-fusion.pt")
    refine = commands.add_parser("refine",help="Compare timing supervision against a trained baseline")
    refine.add_argument("--manifest",default="data/manifest.json")
    refine.add_argument("--baseline",default="models/baseline.pt")
    refine.add_argument("--output",default="models/detector.pt")
    refine.add_argument("--reviews",default="data/ccd-timing-reviews.csv")
    refine.add_argument("--epochs",type=int,default=3)
    ui = commands.add_parser("ui", help="Open the local video analysis workspace")
    ui.add_argument("--port", type=int, default=8765)
    ui.add_argument("--model", default="models/release-7500-regional.pt")
    infer = commands.add_parser("predict", help="Classify one project-local clip")
    infer.add_argument("video")
    infer.add_argument("--model", default="models/detector.pt")
    operating = infer.add_mutually_exclusive_group()
    operating.add_argument("--high-recall", action="store_true", help="Use the bundle's 99%% calibration-recall operating point")
    operating.add_argument("--balanced", action="store_true", help="Use the bundle's 97.5%% calibration-recall operating point")
    test = commands.add_parser("evaluate", help="Evaluate the locked model on external clips")
    test.add_argument("--manifest", default="data/manifest.json")
    test.add_argument("--model", default="models/detector.pt")
    test.add_argument("--split", choices=["external","internal","publisher"], default="external")
    test.add_argument("--output")
    args = p.parse_args()
    try:
        if args.action == "prepare":
            from .data import prepare
            result = dict(Counter(row["split"] for row in prepare(args.reviewed,args.per_class,args.output)))
        elif args.action == "prepare-expanded":
            from .expansion import inventory, build
            from .overlap import audit
            media=inventory()
            audit()
            result=dict(Counter(r["split"] for r in build(media)))
        elif args.action == "train":
            from .model import train
            trained = train(args.manifest,args.output,epochs=args.epochs,frozen_only=args.frozen_only)
            result = dict(model=args.output,selected=trained["selected"],threshold=trained["threshold"])
        elif args.action == "train-temporal":
            from .temporal import train_temporal
            trained = train_temporal(args.manifest, args.output)
            result = dict(model=args.output, selected=trained["selected"], threshold=trained["threshold"])
        elif args.action == "train-near-miss":
            from .near_miss import train_near_miss
            trained = train_near_miss(args.manifest,args.baseline,args.output)
            result = dict(model=args.output,selected=trained["selected"],calibration=trained["calibration"])
        elif args.action == "train-encounter":
            from .encounter import train_encounter
            trained = train_encounter(args.manifest,args.baseline,args.output)
            result = dict(model=args.output,selected=trained["selected"],calibration=trained["calibration"])
        elif args.action == "fit-encounter-expert":
            from .encounter import fit_expert_gate
            trained=fit_expert_gate(args.manifest,args.challenger,args.baseline,args.specialist,args.specialist_manifest,args.output)
            result=dict(model=args.output,selected=trained["selected"],calibration=trained["calibration"])
        elif args.action == "refine":
            from .refine import refine
            trained = refine(args.manifest,args.baseline,args.output,args.reviews,args.epochs)
            result = dict(model=args.output,selected=trained["selected"],selection=trained["selection"],threshold=trained["threshold"])
        elif args.action == "train-long-context":
            from .long_context import train_long
            trained = train_long(args.manifest,args.regional,args.baseline,args.output)
            result = dict(model=args.output,selected=trained["selected"],calibration=trained["calibration"])
        elif args.action == "train-contact":
            from .contact import train_contact
            trained = train_contact(args.manifest,args.baseline,args.output)
            result = dict(model=args.output,selected=trained["selected"],threshold=trained["threshold"],high_recall=trained["high_recall"])
        elif args.action == "fit-sensitive":
            from .contact import fit_sensitive
            trained = fit_sensitive(args.manifest,args.contact,args.specialist,args.specialist_manifest,args.output)
            result = dict(model=args.output,selected=trained["selected"],high_recall=trained["high_recall"])
        elif args.action == "ui":
            from .ui import serve
            serve(args.port, args.model)
            return 0
        elif args.action == "predict":
            from .model import predict
            result = predict(args.video,args.model,args.high_recall,args.balanced)
        else:
            from .model import evaluate
            result = evaluate(args.manifest,args.model,args.output or f"reports/{args.split}.json",args.split)["overall"]
        print(json.dumps(result, allow_nan=False))
    except (OSError, ValueError, RuntimeError) as e:
        print(json.dumps({"error":str(e)}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
