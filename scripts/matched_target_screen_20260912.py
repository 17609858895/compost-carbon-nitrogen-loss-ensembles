from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
source=(ROOT/'scripts/screen_target_transforms.py').read_text(encoding='utf-8')
source=source.replace('seed=20260809 + fold','seed=20260809 + fold * 1000 + 900')
source=source.replace('PROJECT_ROOT / "tables" / "target_transform_screen.csv"','PROJECT_ROOT / "tables/evidence_revision_20260912/matched_target_transform_screen.csv"')
exec(compile(source,str(ROOT/'scripts/screen_target_transforms.py'),'exec'),{'__name__':'__main__','__file__':str(ROOT/'scripts/screen_target_transforms.py')})
