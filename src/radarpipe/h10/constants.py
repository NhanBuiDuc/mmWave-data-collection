"""Hằng số giao thức Polar H10: UUID, lệnh PMD, tần số lấy mẫu.

Tách riêng để các module khác (parser, simulator, test) dùng chung mà không
phải import bleak.

Copied on 2026-10-14 from H10Polar/h10/constants.py (sha256 c8fda47f...); nothing but this note was changed.
"""

# ---------------------------------------------------------------- BLE UUID

DEVICE_NAME_KEYWORD = "Polar"

HR_SERVICE_UUID = "0000180d-0000-1000-8000-00805f9b34fb"
HR_MEASUREMENT_UUID = "00002a37-0000-1000-8000-00805f9b34fb"

BATTERY_LEVEL_UUID = "00002a19-0000-1000-8000-00805f9b34fb"

# Device Information Service: đọc 1 lần lúc kết nối để ghi vào meta.json
DEVICE_INFO_UUIDS = {
    "model": "00002a24-0000-1000-8000-00805f9b34fb",
    "serial": "00002a25-0000-1000-8000-00805f9b34fb",
    "firmware": "00002a26-0000-1000-8000-00805f9b34fb",
    "hardware": "00002a27-0000-1000-8000-00805f9b34fb",
    "manufacturer": "00002a29-0000-1000-8000-00805f9b34fb",
}

# Polar Measurement Data (PMD): stream dữ liệu thô (ECG/ACC/...)
PMD_CONTROL_UUID = "fb005c81-02e7-f387-1cad-8acd2d8df0c8"
PMD_DATA_UUID = "fb005c82-02e7-f387-1cad-8acd2d8df0c8"

# ---------------------------------------------------------------- PMD

PMD_TYPE_ECG = 0x00
PMD_TYPE_PPG = 0x01
PMD_TYPE_ACC = 0x02
PMD_TYPE_PPI = 0x03

PMD_OP_GET_SETTINGS = 0x01
PMD_OP_START = 0x02
PMD_OP_STOP = 0x03

# start ECG: type=0x00, sample rate 130 Hz, resolution 14 bit
ECG_START_CMD = bytearray([0x02, 0x00, 0x00, 0x01, 0x82, 0x00, 0x01, 0x01, 0x0E, 0x00])
ECG_STOP_CMD = bytearray([0x03, 0x00])

# start ACC: type=0x02, sample rate 200 Hz, resolution 16 bit, range +/-8g.
# Thông số này lấy từ chính thiết bị (`--pmd-info`): H10 nhận rate 25/50/100/200,
# resolution 16, range 2/4/8 và KHÔNG có setting CHANNELS - thêm CHANNELS vào
# thì bị trả ERROR INVALID PARAMETER.
ACC_START_CMD = bytearray([0x02, 0x02,
                           0x00, 0x01, 0xC8, 0x00,
                           0x01, 0x01, 0x10, 0x00,
                           0x02, 0x01, 0x08, 0x00])
ACC_STOP_CMD = bytearray([0x03, 0x02])

ECG_SAMPLE_RATE = 130.0
ECG_DT = 1.0 / ECG_SAMPLE_RATE

ACC_SAMPLE_RATE = 200.0
ACC_DT = 1.0 / ACC_SAMPLE_RATE

SAMPLE_RATES = {PMD_TYPE_ECG: ECG_SAMPLE_RATE, PMD_TYPE_ACC: ACC_SAMPLE_RATE}
SAMPLE_DT = {PMD_TYPE_ECG: ECG_DT, PMD_TYPE_ACC: ACC_DT}
PMD_TYPE_NAMES = {PMD_TYPE_ECG: "ECG", PMD_TYPE_PPG: "PPG",
                  PMD_TYPE_ACC: "ACC", PMD_TYPE_PPI: "PPI"}

# PMD timestamp = nanosecond kể từ 2000-01-01T00:00:00Z
PMD_EPOCH_OFFSET = 946684800.0

PMD_ERRORS = {
    0: "SUCCESS",
    1: "ERROR INVALID OP CODE",
    2: "ERROR INVALID MEASUREMENT TYPE",
    3: "ERROR NOT SUPPORTED",
    4: "ERROR INVALID LENGTH",
    5: "ERROR INVALID PARAMETER",
    6: "ERROR ALREADY IN STATE",
    7: "ERROR INVALID RESOLUTION",
    8: "ERROR INVALID SAMPLE RATE",
    9: "ERROR INVALID RANGE",
    10: "ERROR INVALID MTU",
    11: "ERROR INVALID NUMBER OF CHANNELS",
    12: "ERROR INVALID STATE",
    13: "ERROR DEVICE IN CHARGER",
}

PMD_FEATURE_BITS = {
    0: "ECG", 1: "PPG", 2: "ACC", 3: "PPI",
    5: "GYRO", 6: "MAGNETOMETER",
}

PMD_SETTING_NAMES = {
    0x00: "SAMPLE_RATE (Hz)",
    0x01: "RESOLUTION (bit)",
    0x02: "RANGE",
    0x03: "RANGE_MILLIUNIT",
    0x04: "CHANNELS",
}

# nếu đồng hồ RR tích luỹ lệch quá mức này so với thời điểm nhận gói
# (mất gói, vừa reconnect) thì neo lại mốc
RR_REANCHOR_S = 2.0
