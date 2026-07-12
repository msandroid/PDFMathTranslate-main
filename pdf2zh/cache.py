import logging
import os
import json
from typing import Optional

logger = logging.getLogger(__name__)

try:
    from peewee import Model, SqliteDatabase, AutoField, CharField, TextField, SQL
    _HAS_PEEWEE = True
except ImportError:
    _HAS_PEEWEE = False

if _HAS_PEEWEE:
    # we don't init the database here
    db = SqliteDatabase(None)

    class _TranslationCache(Model):
        id = AutoField()
        translate_engine = CharField(max_length=20)
        translate_engine_params = TextField()
        original_text = TextField()
        translation = TextField()

        class Meta:
            database = db
            constraints = [
                SQL(
                    """
                UNIQUE (
                    translate_engine,
                    translate_engine_params,
                    original_text
                    )
                ON CONFLICT REPLACE
                """
                )
            ]
else:
    db = None
    _TranslationCache = None


def _sqlite_cache_enabled() -> bool:
    """Whether to use peewee/SQLite for translation cache persistence.

    iOS embedded PDF jobs run Python on a cooperative pool thread after
    PyEval_SaveThread. GC during translate_stream (e.g. scipy import on page 2)
    can finalize pysqlite statements and trip Apple's interposed sqlite
    (isBulkReadStatement assert). In-memory cache avoids that path.
    """
    if not _HAS_PEEWEE:
        return False
    flag = os.environ.get("PDF2ZH_DISABLE_SQLITE_CACHE", "").strip().lower()
    return flag not in ("1", "true", "yes")


class TranslationCache:
    @staticmethod
    def _sort_dict_recursively(obj):
        if isinstance(obj, dict):
            return {
                k: TranslationCache._sort_dict_recursively(v)
                for k in sorted(obj.keys())
                for v in [obj[k]]
            }
        elif isinstance(obj, list):
            return [TranslationCache._sort_dict_recursively(item) for item in obj]
        return obj

    def __init__(self, translate_engine: str, translate_engine_params: dict = None):
        assert (
            len(translate_engine) < 20
        ), "current cache require translate engine name less than 20 characters"
        self.translate_engine = translate_engine
        self._memory_cache = {}  # In-memory fallback when peewee is unavailable
        self.replace_params(translate_engine_params)

    # The program typically starts multi-threaded translation
    # only after cache parameters are fully configured,
    # so thread safety doesn't need to be considered here.
    def replace_params(self, params: dict = None):
        if params is None:
            params = {}
        self.params = params
        params = self._sort_dict_recursively(params)
        self.translate_engine_params = json.dumps(params)

    def update_params(self, params: dict = None):
        if params is None:
            params = {}
        self.params.update(params)
        self.replace_params(self.params)

    def add_params(self, k: str, v):
        self.params[k] = v
        self.replace_params(self.params)

    # Since peewee and the underlying sqlite are thread-safe,
    # get and set operations don't need locks.
    def get(self, original_text: str) -> Optional[str]:
        if _sqlite_cache_enabled() and _TranslationCache is not None:
            result = _TranslationCache.get_or_none(
                translate_engine=self.translate_engine,
                translate_engine_params=self.translate_engine_params,
                original_text=original_text,
            )
            return result.translation if result else None
        else:
            # In-memory fallback
            key = (self.translate_engine, self.translate_engine_params, original_text)
            return self._memory_cache.get(key)

    def set(self, original_text: str, translation: str):
        if _sqlite_cache_enabled() and _TranslationCache is not None:
            try:
                _TranslationCache.create(
                    translate_engine=self.translate_engine,
                    translate_engine_params=self.translate_engine_params,
                    original_text=original_text,
                    translation=translation,
                )
            except Exception as e:
                logger.debug(f"Error setting cache: {e}")
        else:
            # In-memory fallback
            key = (self.translate_engine, self.translate_engine_params, original_text)
            self._memory_cache[key] = translation

    def set_many(self, pairs: list) -> None:
        """Batch cache writes (one SQLite transaction when peewee is available)."""
        if not pairs:
            return
        if _sqlite_cache_enabled() and _TranslationCache is not None:
            with db.atomic():
                for original_text, translation in pairs:
                    try:
                        _TranslationCache.create(
                            translate_engine=self.translate_engine,
                            translate_engine_params=self.translate_engine_params,
                            original_text=original_text,
                            translation=translation,
                        )
                    except Exception as e:
                        logger.debug(f"Error setting cache (batch): {e}")
        else:
            for original_text, translation in pairs:
                key = (self.translate_engine, self.translate_engine_params, original_text)
                self._memory_cache[key] = translation


def _resolve_cache_folder() -> str:
    """Writable cache directory. iOS embedded apps cannot use ~/.cache (EPERM)."""
    override = os.environ.get("PDF2ZH_CACHE_DIR", "").strip()
    if override:
        return override
    if os.environ.get("PDF2ZH_EMBEDDED", "").strip().lower() in ("1", "true", "yes"):
        import tempfile

        return os.path.join(tempfile.gettempdir(), "pdf2zh")
    return os.path.join(os.path.expanduser("~"), ".cache", "pdf2zh")


def init_db(remove_exists=False):
    if not _HAS_PEEWEE:
        logger.debug("peewee not available, skipping database initialization")
        return
    cache_folder = _resolve_cache_folder()
    try:
        os.makedirs(cache_folder, exist_ok=True)
    except OSError as exc:
        logger.warning(
            "pdf2zh cache folder not writable (%s): %s; SQLite cache disabled",
            cache_folder,
            exc,
        )
        return
    # The current version does not support database migration, so add the version number to the file name.
    cache_db_path = os.path.join(cache_folder, "cache.v1.db")
    if remove_exists and os.path.exists(cache_db_path):
        os.remove(cache_db_path)
    db.init(
        cache_db_path,
        pragmas={
            "journal_mode": "wal",
            "busy_timeout": 1000,
        },
    )
    db.create_tables([_TranslationCache], safe=True)


def init_test_db():
    if not _HAS_PEEWEE:
        return None
    import tempfile

    cache_db_path = tempfile.mktemp(suffix=".db")
    test_db = SqliteDatabase(
        cache_db_path,
        pragmas={
            "journal_mode": "wal",
            "busy_timeout": 1000,
        },
    )
    test_db.bind([_TranslationCache], bind_refs=False, bind_backrefs=False)
    test_db.connect()
    test_db.create_tables([_TranslationCache], safe=True)
    return test_db


def clean_test_db(test_db):
    if not _HAS_PEEWEE or test_db is None:
        return
    test_db.drop_tables([_TranslationCache])
    test_db.close()
    db_path = test_db.database
    if os.path.exists(db_path):
        os.remove(test_db.database)
    wal_path = db_path + "-wal"
    if os.path.exists(wal_path):
        os.remove(wal_path)
    shm_path = db_path + "-shm"
    if os.path.exists(shm_path):
        os.remove(shm_path)


if _sqlite_cache_enabled():
    try:
        init_db()
    except Exception:
        logger.warning("pdf2zh cache init failed at import", exc_info=True)
else:
    logger.debug(
        "pdf2zh SQLite translation cache disabled (PDF2ZH_DISABLE_SQLITE_CACHE); using in-memory cache"
    )
