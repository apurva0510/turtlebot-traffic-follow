#!/usr/bin/env python3
"""Train tape segmentation and evaluate the best weights on the held-out test split."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--model', default='yolo11n-seg.pt')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--image-size', type=int, default=320)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--project', default='runs/lane')
    parser.add_argument('--name', default='tape')
    args = parser.parse_args()
    if not args.data.is_file() or min(args.epochs, args.image_size, args.batch) <= 0:
        parser.error('Supply an existing data YAML and positive training settings')
    import yaml
    from ultralytics import YOLO
    data = yaml.safe_load(args.data.read_text())
    names = data.get('names', {})
    names = list(names.values()) if isinstance(names, dict) else names
    if names != ['tape'] or not all(split in data for split in ('train', 'val', 'test')):
        parser.error('Data must have one class named tape and train/val/test splits')
    model = YOLO(args.model)
    if model.task != 'segment':
        parser.error('Supply segmentation weights, such as yolo11n-seg.pt')
    model.train(data=str(args.data.resolve()), epochs=args.epochs,
                imgsz=args.image_size, batch=args.batch, device=args.device,
                project=args.project, name=args.name, seed=19,
                fliplr=0.0, flipud=0.0, mosaic=0.0, mixup=0.0,
                hsv_h=0.015, hsv_s=0.4, hsv_v=0.4,
                mask_ratio=1, overlap_mask=False)
    best = Path(model.trainer.best)
    YOLO(str(best)).val(data=str(args.data.resolve()), split='test',
                        imgsz=args.image_size, device=args.device)
    print(f'Best lane model: {best.resolve()}')


if __name__ == '__main__':
    main()
