"""Give every SVG text element an identity and explicit containment status."""
from pathlib import Path
import argparse
import re


def classify(path):
    source = path.read_text()
    count = 0
    def mark(match):
        nonlocal count
        count += 1
        tag = match.group(0)
        if not re.search(r'\bid=', tag):
            tag = tag[:-1] + f' id="{path.stem}-text-{count:04d}">'
        if 'data-container=' not in tag and 'data-containment=' not in tag:
            tag = tag[:-1] + ' data-containment="free">'
        return tag
    path.write_text(re.sub(r'<text\b[^>]*>', mark, source))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('paths', type=Path, nargs='+')
    args = parser.parse_args()
    for path in args.paths:
        for svg in sorted(path.glob('*.svg')) if path.is_dir() else [path]:
            classify(svg)
