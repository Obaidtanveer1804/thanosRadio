# thanosRadio

Radio experiments with low-cost microcontrollers.

## Layout

| Path | Contents |
| --- | --- |
| `espsdr/firmware/esp-sdr` | ESP-SDR firmware (fork of [ESPARGOS/esp-sdr](https://github.com/ESPARGOS/esp-sdr)) |
| `espsdr/web/esp-web-sdr` | Browser SDR client and flasher (fork of [ESPARGOS/esp-web-sdr](https://github.com/ESPARGOS/esp-web-sdr)) |
| `espsdr/tools` | Python capture and analysis scripts |
| `stm32` | STM32 projects |
| `router` | Router projects |

## Setup

```bash
git clone --recurse-submodules https://github.com/Obaidtanveer1804/thanosRadio.git
cd thanosRadio
git -C espsdr/firmware/esp-sdr remote add upstream https://github.com/ESPARGOS/esp-sdr
git -C espsdr/web/esp-web-sdr remote add upstream https://github.com/ESPARGOS/esp-web-sdr
python3 -m venv espsdr/.venv
espsdr/.venv/bin/pip install -r espsdr/requirements.txt
```

## Tools

Hardware: ESP32 DevKit V1 running ESP-SDR, connected over USB serial (2 Mbaud).

```bash
cd espsdr
.venv/bin/python tools/espsdr_capture.py info --port /dev/ttyACM0
.venv/bin/python tools/espsdr_capture.py sweep --port /dev/ttyACM0 --start 2402 --stop 2482 --step 10
.venv/bin/python tools/wifi_onoff.py --port /dev/ttyACM0
.venv/bin/python tools/plot_captures.py
```

Captures are written to `espsdr/tools/captures/` and plots to `espsdr/tools/plots/`, both with timestamped file names.

## Updating the forks

```bash
cd espsdr/firmware/esp-sdr
git fetch upstream
git merge upstream/main
git push origin main
cd ../../..
git add espsdr/firmware/esp-sdr
git commit -m "Update esp-sdr"
```

## Licenses

The submodules keep their upstream licenses. See the `LICENSE` file in each.
