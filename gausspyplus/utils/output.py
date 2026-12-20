import os
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional, Union


def set_up_logger(parentDirname: Union[str, Path], filename: str, method: str = "g+_decomposition") -> logging.Logger:
    #  setting up logger
    now = datetime.now()
    date_string = "{}{}{}-{}{}{}".format(
        now.year,
        str(now.month).zfill(2),
        str(now.day).zfill(2),
        str(now.hour).zfill(2),
        str(now.minute).zfill(2),
        str(now.second).zfill(2),
    )

    dirname = os.path.join(parentDirname, "gpy_log")
    if not os.path.exists(dirname):
        os.makedirs(dirname)
    filename = os.path.splitext(os.path.basename(filename))[0]

    logname = os.path.join(dirname, f"{date_string}_{method}_{filename}.log")

    #  A package logger with one file handler per stage run. 'logging.basicConfig' (used before) configures the
    #  root logger only once per process, so a later stage in the same session (e.g. phase 3 after phase 1) kept
    #  writing into the first stage's file. Replacing the handler here gives every run its own log file, and the
    #  root logger (and so matplotlib's DEBUG output and the user's own logging setup) is left alone.
    logger = logging.getLogger("gausspyplus")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    for handler in list(logger.handlers):
        if getattr(handler, "_gausspyplus_stage_log", False):
            logger.removeHandler(handler)
            handler.close()
    handler = logging.FileHandler(logname, mode="a")
    handler.setFormatter(
        logging.Formatter(fmt="%(asctime)s,%(msecs)d %(name)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    )
    handler._gausspyplus_stage_log = True
    logger.addHandler(handler)
    return logger


def make_pretty_header(string: str) -> str:
    """Return a nicely formatted heading."""
    line = "=" * len(string)
    return f"\n{line}\n{string}\n{line}"


def say(
    message: str,
    task: Optional[Literal["save"]] = None,
    verbose: bool = True,
    logger: bool = False,
    end: Optional[str] = None,
) -> None:
    """Diagnostic messages."""
    note_prefix = {"save": "SAVED FILE: ", None: ""}
    stdout_format = {
        "save": lambda msg: f"\033[92m{note_prefix['save']}\033[0m{msg}",
        None: lambda msg: msg,
    }

    if logger:
        logger.info(f"{note_prefix[task]} {message}")
    if verbose:
        print(stdout_format[task](message), end=end)


def format_warning(message, category, filename, lineno, file=None, line=None):
    sys.stderr.write("\n\033[93mWARNING:\033[0m {}: {}\n".format(category.__name__, message))
