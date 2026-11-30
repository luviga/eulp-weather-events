"""eulp-weather-events: recompute heating and cooling in NREL ResStock and ComStock building load files of a base year
for the days of an observed weather event, keeping every other end use as in the base year."""
from .inject import fit_predict, inject_building, inject_folder, inject_hourly
from .settings import Settings, SettingsError, from_dict, load

__version__ = "0.2.0"
__all__ = ["fit_predict", "inject_building", "inject_folder", "inject_hourly", "Settings", "SettingsError",
           "from_dict", "load", "__version__"]
