"""코드 규칙 검사: 패키지의 모든 함수(중첩 함수 포함)에 docstring과 타입 힌트가 있는지, 경로 꼼수가 없는지 확인합니다."""
import ast
from pathlib import Path

from statrec import paths

PACKAGE_DIR = paths.ROOT / "src" / "statrec"


def _functions(path: Path) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    """파일 안의 모든 함수 정의 노드를 돌려줍니다."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]


def _missing(path: Path) -> list[str]:
    """docstring, 인자 타입, 반환 타입이 빠진 함수를 '파일:줄 함수명 (빠진 것)' 형태로 모읍니다."""
    problems = []
    for fn in _functions(path):
        lacks = []
        if ast.get_docstring(fn) is None:
            lacks.append("docstring")
        args = fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
        args += [a for a in (fn.args.vararg, fn.args.kwarg) if a is not None]
        untyped = [a.arg for a in args if a.annotation is None and a.arg not in ("self", "cls")]
        if untyped:
            lacks.append(f"인자 타입 {untyped}")
        if fn.returns is None:
            lacks.append("반환 타입")
        if lacks:
            problems.append(f"{path.relative_to(paths.ROOT)}:{fn.lineno} {fn.name} ({', '.join(lacks)})")
    return problems


def test_every_function_has_docstring_and_type_hints() -> None:
    """src/statrec 아래 모든 함수에 docstring, 인자 타입, 반환 타입이 있어야 합니다."""
    problems = [p for f in sorted(PACKAGE_DIR.rglob("*.py")) for p in _missing(f)]
    assert not problems, "\n".join(problems)


def test_no_path_hacks() -> None:
    """패키지는 설치로 import되므로 sys.path 조작이나 작업 폴더 변경이 없어야 합니다."""
    offenders = [str(f.relative_to(paths.ROOT)) for f in [*PACKAGE_DIR.rglob("*.py"), *(paths.ROOT / "tests").glob("*.py")]
                 if f.name != Path(__file__).name
                 and any(s in f.read_text(encoding="utf-8") for s in ("sys.path.insert", "os.chdir("))]
    assert not offenders, offenders


if __name__ == "__main__":
    test_every_function_has_docstring_and_type_hints()
    test_no_path_hacks()
    print("전체 테스트 통과")
