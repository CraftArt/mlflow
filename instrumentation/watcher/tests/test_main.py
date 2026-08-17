import sys
from unittest.mock import MagicMock, patch

from watcher.__main__ import main


@patch("watcher.__main__.TaskWatcher")
@patch("watcher.__main__.WatcherConfig")
def test_main_starts_and_stops(mock_config_cls, mock_watcher_cls):
    mock_config = MagicMock()
    mock_config_cls.from_env.return_value = mock_config
    mock_watcher = MagicMock()
    mock_watcher_cls.return_value = mock_watcher

    # Simulate KeyboardInterrupt to stop the watcher
    with patch("watcher.__main__.time.sleep", side_effect=KeyboardInterrupt):
        result = main()

    assert result == 0
    mock_watcher.start.assert_called_once()
    mock_watcher.stop.assert_called_once()


@patch("watcher.__main__.TaskWatcher")
@patch("watcher.__main__.WatcherConfig")
def test_main_handles_missing_tasks_dir(mock_config_cls, mock_watcher_cls):
    from pathlib import Path
    import tempfile

    mock_config = MagicMock()
    mock_config.global_storage_path = Path(tempfile.mkdtemp())
    mock_config_cls.from_env.return_value = mock_config
    mock_watcher = MagicMock()
    mock_watcher_cls.return_value = mock_watcher

    with patch("watcher.__main__.time.sleep", side_effect=KeyboardInterrupt):
        result = main()

    assert result == 0
