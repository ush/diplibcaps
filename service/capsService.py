import os
import re
import unicodedata
from loguru import logger

ALPHA = 1.5
BETA = 0
GAMMA = 1

SINGLE_CHAR_WHITELIST = frozenset("вксуоаия") | frozenset("ai")
LEGAL_PUNCT = frozenset(".,:;-–—()[]{}\"'«»„/№%!?")

BUSINESS_REGEXES = (
    re.compile(r"^\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4}$"),
    re.compile(r"^\d{4}-\d{2}-\d{2}$"),
    re.compile(r"^\d{1,3}([ .,]\d{3})*([.,]\d{1,2})?$"),
    re.compile(r"^\d+([.,]\d+)?$"),
    re.compile(r"^\d{10}$"),
    re.compile(r"^\d{12}$"),
    re.compile(r"^\d{13}$"),
    re.compile(r"^\d{15}$"),
    re.compile(r"^\+?[78][\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-()]*\d{2}[\s\-()]*\d{2}$"),
    re.compile(r"^[\w.+\-]+@[\w\-]+\.[\w.\-]+$"),
    re.compile(r"^(https?://)?(www\.)?[\w\-]+(\.[\w\-]+)+(/[\w\-./?#%=&+]*)?$"),
    re.compile(r"^[A-ZА-ЯЁ0-9][A-ZА-ЯЁ0-9\-/]{2,}$"),
    re.compile(r"^№\s*\d+([\-/]\w+)?$"),
)

TOKEN_RE = re.compile(r"\S+")
EDGE_PUNCT = ".,:;!?()[]{}\"'«»„"


class capsService:
    def __init__(self, dictionary_paths=("russian.txt", "english.txt")):
        self.lexicon = set()
        for path in dictionary_paths:
            self.loadLexicon(path)
        logger.info(f"capsService initialized (lexicon size={len(self.lexicon)}, alpha={ALPHA}, beta={BETA}, gamma={GAMMA})")

    def loadLexicon(self, path):
        if not os.path.exists(path):
            logger.warning(f"capsService: lexicon {path} not found")
            return
        for enc in ('utf-8', 'utf-16', 'windows-1251'):
            try:
                with open(path, 'r', encoding=enc) as f:
                    for line in f:
                        w = line.strip().lower()
                        if w:
                            self.lexicon.add(w)
                logger.info(f"capsService: loaded {path} using {enc}")
                return
            except Exception as e:
                logger.debug(f"capsService: failed to load {path} with {enc}: {e}")
        logger.error(f"capsService: could not load {path} with any encoding")

    def tokenize(self, text):
        return TOKEN_RE.findall(text or "")

    def stripEdgePunct(self, token):
        return token.strip(EDGE_PUNCT)

    def isAlphanumericUnicode(self, ch):
        cat = unicodedata.category(ch)
        return cat.startswith("L") or cat == "Nd"

    def computeVBase(self, text):
        return sum(1 for c in text if not c.isspace())

    def computePChar(self, text):
        v_base = self.computeVBase(text)
        if v_base == 0:
            return 0.0
        valid = sum(
            1 for c in text
            if not c.isspace() and (self.isAlphanumericUnicode(c) or c in LEGAL_PUNCT)
        )
        return valid / v_base

    def computeCStruct(self, tokens):
        if not tokens:
            return 0.0
        isolated = sum(1 for t in tokens if len(t) == 1 and t.lower() not in SINGLE_CHAR_WHITELIST)
        return 1.0 - min(1.0, isolated / len(tokens))

    def isTokenValid(self, token):
        stripped = self.stripEdgePunct(token)
        if not stripped:
            return False
        if self.lexicon and stripped.lower() in self.lexicon:
            return True
        for pattern in BUSINESS_REGEXES:
            if pattern.match(stripped):
                return True
        return False

    def computeVLex(self, tokens):
        if not tokens:
            return 0.0
        valid = sum(1 for t in tokens if self.isTokenValid(t))
        return valid / len(tokens)

    def computeCaps(self, text):
        text = text or ""
        tokens = self.tokenize(text)
        v_base = self.computeVBase(text)
        p_char = self.computePChar(text)
        c_struct = self.computeCStruct(tokens)
        v_lex = self.computeVLex(tokens)
        return (
            v_base
            * (p_char ** ALPHA)
            * (c_struct ** BETA)
            * (v_lex ** GAMMA)
        )
