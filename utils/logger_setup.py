import logging
import streamlit as st
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Union, Optional, Dict

import yaml


def _setup_logger(type_name: str):
    if not st.session_state.get('logging_initialized', False):
        raise RuntimeError("Call configure_loggers() first")

    params = {
        **st.session_state['config']["logs"]["default"],
        **st.session_state['config']["logs"]["types"].get(type_name, {}),
    }
    logger_name = params.get("name", f"segmentation_bg.{type_name}")
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        return logger

    if params.get("file", True):
        type_log_dir = st.session_state['log_dir'] / logger_name
        type_log_dir.mkdir(parents=True, exist_ok=True)

    fmt = params.get("fmt", "%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    datefmt = params.get("datefmt", "%Y-%m-%d %H:%M:%S")
    use_colors = params.get("use_colors", False)

    if use_colors:
        try:
            import colorlog

            formatter = colorlog.ColoredFormatter(
                fmt=fmt,
                datefmt=datefmt,
                log_colors={
                    "DEBUG": "cyan",
                    "INFO": "green",
                    "WARNING": "yellow",
                    "ERROR": "red",
                    "CRITICAL": "red,bg_white",
                },
                style="%",
            )
        except ImportError:
            formatter = logging.Formatter(fmt=fmt, datefmt=datefmt)
    else:
        formatter = logging.Formatter(fmt=fmt, datefmt=datefmt)

    if params.get("console", True):
        console = logging.StreamHandler()
        level = params.get("console_level", "INFO")
        if not isinstance(level, int):
            level = getattr(logging, level.upper(), logging.INFO)
        console.setLevel(level)
        console.setFormatter(formatter)
        logger.addHandler(console)

    if params.get("file", True):
        file = RotatingFileHandler(
            filename=str(
                type_log_dir / datetime.now().strftime(params["filename_pattern"])
            ),
            maxBytes=params.get("max_bytes", 10_485_760),
            backupCount=params.get("backup_count", 5),
            encoding=params.get("encoding", "utf-8"),
        )

        level = params.get("file_level", "INFO")
        if not isinstance(level, int):
            level = getattr(logging, level.upper(), logging.INFO)
        file.setLevel(level)

        file.setFormatter(formatter)
        logger.addHandler(file)

    return logger


def init_logging(config: dict, log_dir: Union[str, Path]):
    if not st.session_state.get('logging_initialized', False):
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)

        st.session_state['logging_initialized'] = True
        st.session_state['config'] = config
        st.session_state['log_dir'] = log_dir


def get_logger(type_name: str, config: Optional[Dict] = None, log_dir: Optional[Union[str, Path]] = None):
    if not st.session_state.get('logging_initialized', False):
        current_dir = Path(__file__).parent.parent
        log_dir = log_dir if log_dir else current_dir / "logs"
        if not config:
            config_path = current_dir / "config.yaml"
            with open(config_path) as f:
                config = yaml.safe_load(f)

        init_logging(config, log_dir)
    return _setup_logger(type_name)


if __name__ == "__main__":
    if not st.session_state.get('logging_initialized', False):
        current_dir = Path(__file__).parent.parent
        log_dir = current_dir / "logs"
        config_path = current_dir / "config.yaml"
        with open(config_path) as f:
            config = yaml.safe_load(f)

        init_logging(config, log_dir)