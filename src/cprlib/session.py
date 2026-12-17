"""Public ``CprSession`` facade (L5), mirroring ``ptxlib.PtxSession``."""

from __future__ import annotations

from ._parsing.parser import ParsedCprSession
from .editor import CprSessionEditor


class CprSession(ParsedCprSession):
    """Decoded modern Cubase/Nuendo ``.cpr`` session."""

    def edit(self) -> CprSessionEditor:
        """Return a transactional :class:`CprSessionEditor` initialized from this session's raw bytes."""
        return CprSessionEditor(self.raw_bytes)
