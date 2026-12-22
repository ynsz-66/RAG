import logging

from rich.console import Console
from rich.logging import RichHandler


def setup_logging(
    verbose: bool = False, loggers: tuple[str, ...] = ("rag",)
) -> None:
    """Rich log lines on stderr for ``loggers``: INFO, or DEBUG if verbose.

    An app using this package adds its own: ``loggers=("rag", "backend")``.
    stderr, not Rich's default stdout: stdout is the MCP stdio transport.
    Third-party loggers stay at WARNING, except httpx at INFO if verbose.
    """
    logging.basicConfig(
        level=logging.WARNING,
        format="%(message)s",
        handlers=[RichHandler(
            console=Console(stderr=True), show_path=False, show_time=False,
        )],
    )
    for name in loggers:
        logging.getLogger(name).setLevel(
            logging.DEBUG if verbose else logging.INFO
        )
    if verbose:  # httpx logs every request (method, URL, status) at INFO
        logging.getLogger("httpx").setLevel(logging.INFO)
