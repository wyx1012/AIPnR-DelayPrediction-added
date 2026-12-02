"""Fetch only the two Phase 3B timing families at the pinned LFS revision."""
from src.timing import phase3a_download

phase3a_download.RUN = phase3a_download.ROOT / "phase3_multifamily"
phase3a_download.OBJECTS = tuple(
    f"{family}-part-{part}"
    for family in ("RISCY", "RISCY-FPU")
    for part in ("aa", "ab", "ac")
)

if __name__ == "__main__":
    phase3a_download.main()
