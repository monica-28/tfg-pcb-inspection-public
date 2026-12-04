"""Export reviewed source without Git history or experimental artifacts."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]


def export_source(destination):
    files = [ROOT / name for name in (
        'README.md', '.gitignore', 'pyproject.toml',
        'requirements.txt', 'environment.yml',
    )]
    for folder in ('src', 'scripts'):
        files.extend(p for p in (ROOT / folder).rglob('*.py')
                     if '__pycache__' not in p.parts)
    files.extend((ROOT / 'notebooks' / 'leds').rglob('*.ipynb'))
    files.extend(p for p in (ROOT / 'data' / 'leds').rglob('*')
                 if p.is_file() and p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp'))
    # Exclusive creation prevents overwriting an existing export.
    with ZipFile(destination, 'x', compression=ZIP_DEFLATED) as archive:
        for path in sorted(files):
            content = path.read_bytes()
            if path.suffix == '.ipynb':
                notebook = json.loads(content)
                for cell in notebook['cells']:
                    cell['metadata'] = {}
                    cell.pop('attachments', None)
                    if cell['cell_type'] == 'code':
                        cell['outputs'] = []
                        cell['execution_count'] = None
                notebook['metadata'] = {
                    key: value for key, value in notebook.get('metadata', {}).items()
                    if key in ('kernelspec', 'language_info')
                }
                content = (json.dumps(notebook, ensure_ascii=False, indent=1) + '\n').encode()
            archive.writestr(path.relative_to(ROOT).as_posix(), content)
    return len(files)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(f'Exported {export_source(args.output)} source files.')
