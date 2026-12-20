try:
    import colorama

    colorama.init(autoreset=True)
except ImportError:
    pass


def _ensure_dotenv_loaded() -> None:
    try:
        from .utils.dotenv_utils import load_app_dotenv

        load_app_dotenv(override=False)
    except Exception:
        pass


# 延迟导入，避免在 --help 或仅读取 manga_translator.config 时加载大型库（torch/tqdm/einops）
def __getattr__(name):
    """延迟导入 MangaTranslator 等类"""
    if name in ['MangaTranslator', 'Config', 'Context']:
        _ensure_dotenv_loaded()
        from .manga_translator import Config, Context, MangaTranslator
        globals()[name] = locals()[name]
        return locals()[name]
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
