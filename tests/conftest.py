"""테스트는 항상 공개용 예시 데이터(examples/)로 돌립니다. private/ 폴더가 있어도 결과가 같게 하기 위해서입니다."""
import os
from pathlib import Path

os.environ.setdefault("STATREC_DATA", str(Path(__file__).resolve().parents[1] / "examples"))
