"""Run generated Rust only inside a disposable, offline container."""

import logging
import re
import subprocess

IMAGE = "rust:1.85.1-bookworm"
TESTS = {
    "coding_borrow": """
        assert_eq!(first_word("  "), None);
        assert_eq!(first_word("  one two"), Some("one"));
        let s = String::from("abc\\txyz");
        assert_eq!(first_word(&s).unwrap().as_ptr(), s.as_ptr());
    """,
    "coding_iter": """
        assert_eq!(evens(&[3, -2, 0, -2, 5, 4]), vec![-2, 0, -2, 4]);
        assert!(evens(&[]).is_empty());
    """,
    "coding_parse": """
        assert_eq!(numbers(&["1","-3"]).unwrap(), vec![1,-3]);
        assert!(numbers(&[]).unwrap().is_empty());
        assert_eq!(numbers(&["1","bad",""]).unwrap_err(), "bad".parse::<i32>().unwrap_err());
    """,
}

# Keep the harness separate from the candidate crate and never interpolate generated text.
RUN = """
rustc --version >/dev/null || exit 40
rustc --edition 2021 --crate-type lib --crate-name answer - || exit 41
printf '%s' "$HARNESS" | rustc --edition 2021 --extern answer=libanswer.rlib -o check - || exit 41
timeout -k 1 3 ./check || exit 42
"""


def check_rust(task: str, response: str) -> str:
    """Compile and test a generated Rust response in an isolated container."""
    block = re.search(r"```(?:rust|rs)?\s*\n(.*?)```", response, re.DOTALL)
    code = block[1] if block else response
    harness = "use answer::*; fn main() {" + TESTS[task] + "}"
    try:
        result = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "-i",
                "--pull=never",
                "--network=none",
                "--read-only",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--user=65534:65534",
                "--memory=512m",
                "--cpus=1",
                "--pids-limit=64",
                "--tmpfs=/tmp:exec,size=96m,mode=1777",
                "-w",
                "/tmp",
                "-e",
                f"HARNESS={harness}",
                IMAGE,
                "timeout",
                "-k",
                "1",
                "20",
                "sh",
                "-c",
                RUN,
            ],
            input=code.encode(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logging.warning("Rust isolation unavailable: %s", exc)
        return "unverified"
    if result.returncode not in (0, 41, 42):
        logging.warning(
            "Rust isolation failed (exit %d); verify Docker and %s", result.returncode, IMAGE
        )
        return "unverified"
    return {0: "passed", 41: "compile_failed", 42: "test_failed"}[result.returncode]
