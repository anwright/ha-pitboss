"""
Custom integration to integrate PitBoss grills and smokers with Home Assistant.

For more details about this integration, please refer to
https://github.com/dknowles2/ha-pitboss
"""

from asyncio import Task
from collections.abc import Callable

from bleak.backends.device import BLEDevice
from homeassistant.components import bluetooth
from homeassistant.components.bluetooth.match import LOCAL_NAME
from homeassistant.config_entries import ConfigEntry, ConfigEntryState
from homeassistant.const import (
    CONF_DEVICE_ID,
    CONF_HOST,
    CONF_MODEL,
    CONF_PASSWORD,
    CONF_PROTOCOL,
    Platform,
)
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import ConfigEntryError, ConfigEntryNotReady
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.typing import ConfigType
from homeassistant.helpers.update_coordinator import UpdateFailed
from pytboss import api, ble, grills, http, wss
from pytboss.exceptions import InvalidGrill
from pytboss.transport import Transport

from .const import (
    DEFAULT_PROTOCOL,
    DOMAIN,
    LOGGER,
    MANUFACTURER,
    PROTOCOL_BLE,
    PROTOCOL_LOCAL,
    PROTOCOL_WSS,
)
from .coordinator import PitBossDataUpdateCoordinator
from .services import async_register_services

CONFIG_SCHEMA = cv.config_entry_only_config_schema(DOMAIN)

PLATFORMS: list[Platform] = [
    Platform.BINARY_SENSOR,
    Platform.BUTTON,
    Platform.CLIMATE,
    Platform.LIGHT,
    Platform.NUMBER,
    Platform.SELECT,
    Platform.SENSOR,
    Platform.SWITCH,
]


def _connect_ble(
    hass: HomeAssistant, entry: ConfigEntry, device_id: str
) -> tuple[ble.BleConnection, Callable[[], None]]:
    if not bluetooth.async_scanner_count(hass, connectable=True):
        raise ConfigEntryNotReady("No connectable Bluetooth adapter available")

    conn = ble.BleConnection(None, loop=hass.loop)  # type: ignore
    reconnect_task: Task[None] | None = None

    async def reset_device(ble_device: BLEDevice) -> None:
        if hass.is_stopping or entry.state not in (
            ConfigEntryState.SETUP_IN_PROGRESS,
            ConfigEntryState.LOADED,
        ):
            return
        try:
            await conn.reset_device(ble_device)
        except Exception as ex:  # noqa: BLE001
            LOGGER.debug("Could not connect to %s over Bluetooth: %s", device_id, ex)
            return
        if conn.is_connected() and (
            coordinator := hass.data.get(DOMAIN, {}).get(entry.entry_id)
        ):
            await coordinator.async_request_refresh()

    @callback
    def _schedule_reconnect(ble_device: BLEDevice) -> None:
        nonlocal reconnect_task
        if conn.is_connected() or (
            reconnect_task is not None and not reconnect_task.done()
        ):
            return
        reconnect_task = entry.async_create_task(
            hass, reset_device(ble_device), eager_start=False
        )

    @callback
    def _detection_callback(
        service_info: bluetooth.BluetoothServiceInfoBleak,
        change: bluetooth.BluetoothChange,
    ) -> None:
        LOGGER.debug("Bluetooth device detected: %s (%s)", service_info, change)
        _schedule_reconnect(service_info.device)

    @callback
    def _reconnect_from_history() -> None:
        # HA can suppress identical advertisements even after a GATT drop.
        # Use its newest matching device since the grill can change addresses.
        if entry.state is not ConfigEntryState.LOADED:
            return
        discovered = bluetooth.async_discovered_service_info(hass, connectable=True)
        latest = max(
            (info for info in discovered if info.name == device_id),
            key=lambda info: info.time,
            default=None,
        )
        if latest is not None:
            _schedule_reconnect(latest.device)

    entry.async_on_unload(
        bluetooth.async_register_callback(
            hass,
            _detection_callback,
            bluetooth.BluetoothCallbackMatcher({LOCAL_NAME: device_id}),
            bluetooth.BluetoothScanningMode.ACTIVE,
            replay=bluetooth.BluetoothCallbackReplay.NEWEST_FIRST,
        )
    )

    return conn, _reconnect_from_history


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Set up the integration.

    Actions belong to the integration rather than to any one grill, so they
    are registered once here instead of per config entry.
    """
    async_register_services(hass)
    return True


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up this integration using UI."""
    hass.data.setdefault(DOMAIN, {})
    device_id = entry.data[CONF_DEVICE_ID]
    model = entry.data[CONF_MODEL]
    password = entry.data.get(CONF_PASSWORD, "")
    conn: Transport
    reconnect_ble = None

    if (protocol := entry.data.get(CONF_PROTOCOL, DEFAULT_PROTOCOL)) == PROTOCOL_WSS:
        conn = wss.WebSocketConnection(
            device_id, session=async_get_clientsession(hass), loop=hass.loop
        )
    elif protocol == PROTOCOL_LOCAL:
        conn = http.HttpConnection(
            entry.data[CONF_HOST], session=async_get_clientsession(hass), loop=hass.loop
        )
    elif protocol == PROTOCOL_BLE:
        conn, reconnect_ble = _connect_ble(hass, entry, device_id)
    else:
        raise ValueError(f"Unknown protocol: {protocol}")

    # The prefix the grill advertises names its control board, and a few
    # models were sold on two board generations that do not parse alike.
    # Resolving by model name alone picks the board the vendor lists most
    # recently, which is the wrong one for every grill on the older board.
    control_board: str | None = device_id.split("-")[0]
    try:
        spec = await hass.async_add_executor_job(grills.get_grill, model, control_board)
    except InvalidGrill:
        # An entry from the era of board remapping can hold a model that was
        # never sold under the advertised prefix. Resolving by name alone is
        # what every release so far did, so those keep working unchanged.
        LOGGER.warning(
            "Model %s has no variant on control board %s; "
            "using the vendor's latest listing for it",
            model,
            control_board,
        )
        control_board = None
        try:
            spec = await hass.async_add_executor_job(grills.get_grill, model, None)
        except InvalidGrill as ex:
            # Not "not ready": `api.start()` would raise this again on every
            # retry, and no amount of waiting introduces a model to the
            # catalogue. Asking the user to reconfigure is the only way out.
            raise ConfigEntryError(f"Unknown grill model: {model}") from ex

    # Constructed inline: since spec resolution moved into `start()`, the
    # constructor only assigns attributes. Pre-populating `spec` lets platforms
    # create entities even when the grill is powered off and `start()` has not
    # yet succeeded.
    pitboss = api.PitBoss(conn, model, password=password, control_board=control_board)
    if getattr(pitboss, "spec", None) is None:
        pitboss.spec = spec
    device_info = DeviceInfo(
        identifiers={(DOMAIN, device_id)},
        name=device_id,
        model=model,
        manufacturer=MANUFACTURER,
    )
    hass.data[DOMAIN][entry.entry_id] = coordinator = PitBossDataUpdateCoordinator(
        hass,
        device_info,
        pitboss,
        # HTTP is request/response: no background reconnect exists, so the
        # poll loop has to be the one to re-establish a dropped grill.
        reconnect_on_poll=protocol == PROTOCOL_LOCAL,
        reconnect_ble=reconnect_ble,
    )
    try:
        await coordinator.async_config_entry_first_refresh()
    except ConfigEntryNotReady as ex:
        if ex.__cause__ is not None and not isinstance(
            ex.__cause__, (UpdateFailed, TimeoutError)
        ):
            hass.data[DOMAIN].pop(entry.entry_id, None)
            await conn.disconnect()
            await pitboss.stop()
            raise
        # A grill that is powered off or unplugged is its ordinary state,
        # not a broken integration. Keep the transport and coordinator alive
        # so entities load as unavailable and come online automatically when
        # the grill is powered on.
        LOGGER.debug(
            "Grill %s is not reachable at setup (%s); continuing in background",
            device_id,
            ex.__cause__ or ex,
        )
    except Exception:
        # Any other failure (such as ConfigEntryAuthFailed or an unexpected
        # error) aborts the setup, so the transport has to be released.
        # Catching only ConfigEntryNotReady stranded the socket and its
        # receive task on every other error, and each retry added another.
        hass.data[DOMAIN].pop(entry.entry_id, None)
        await conn.disconnect()
        await pitboss.stop()
        raise

    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    entry.async_on_unload(entry.add_update_listener(_async_options_updated))
    return True


RELOAD_OPTIONS: frozenset[str] = frozenset()
"""Options whose change requires reloading the entry.

Empty because every option that exists today -- the remote-start toggle --
is read live where it is used. An option that fixes something at entity
registration (a display unit, a polling interval baked into the
coordinator) belongs in this set when it is added.

The set exists because reloading unconditionally has a real cost: on
Bluetooth a reload waits for the grill to advertise again, so flipping a
toggle while the grill was asleep took the whole integration down --
entities and all -- until the grill next woke up. The listener stays
registered so a future option cannot forget to think about this; it just
reloads only when the option asks for it.
"""


async def _async_options_updated(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Reload when an option that needs a reload changes."""
    if RELOAD_OPTIONS:
        await hass.config_entries.async_reload(entry.entry_id)


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Handle removal of an entry."""
    if unloaded := await hass.config_entries.async_unload_platforms(entry, PLATFORMS):
        coordinator: PitBossDataUpdateCoordinator = hass.data[DOMAIN].pop(
            entry.entry_id
        )
        # The coordinator holds a settle timer of its own, which nothing else
        # unschedules on unload.
        await coordinator.async_shutdown()
        await coordinator.api.stop()
    return unloaded
