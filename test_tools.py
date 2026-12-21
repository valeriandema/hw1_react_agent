"""Unit-тести інструментів. Запуск: pytest test_tools.py -v"""

import pytest
from pydantic import ValidationError
from tools import (
    City,
    Status,
    calculate_delivery_cost,
    check_storage_fee,
    days_ago,
    list_parcels,
    track_parcel,
)

# Окремі дані для тестів, щоб не залежати від PARCELS у tools.py
TTN_FREE = "11110000000001"
TTN_PAID = "11110000000002"
TTN_ON_THE_WAY = "11110000000003"

TEST_PARCELS = [
    {
        "ttn": TTN_FREE,
        "status": Status.IN_BRANCH,
        "city": City.KYIV,
        "branch": 1,
        "arrived_at": days_ago(2),
    },
    {
        "ttn": TTN_PAID,
        "status": Status.IN_BRANCH,
        "city": City.LVIV,
        "branch": 2,
        "arrived_at": days_ago(10),
    },
    {
        "ttn": TTN_ON_THE_WAY,
        "status": Status.ON_THE_WAY,
        "city": City.ODESA,
        "branch": 3,
        "arrived_at": None,
    },
]


@pytest.fixture(autouse=True)
def use_test_parcels(monkeypatch):
    monkeypatch.setattr("tools.PARCELS", TEST_PARCELS)


def delivery_cost(city_from, city_to, weight_kg):
    return calculate_delivery_cost.invoke(
        {"city_from": city_from, "city_to": city_to, "weight_kg": weight_kg}
    )


def test_list_parcels_in_branch():
    result = list_parcels.invoke({"status": "у відділенні"})
    assert [p["ttn"] for p in result] == [TTN_FREE, TTN_PAID]


def test_list_parcels_normalizes_status():
    result = list_parcels.invoke({"status": "  В дорозі "})
    assert [p["ttn"] for p in result] == [TTN_ON_THE_WAY]


def test_list_parcels_rejects_unknown_status():
    with pytest.raises(ValidationError, match="Невідомий статус"):
        list_parcels.invoke({"status": "загублено"})


def test_track_parcel_found():
    result = track_parcel.invoke({"ttn": "1111 0000 0000 03"})
    assert result["status"] == Status.ON_THE_WAY
    assert result["city"] == City.ODESA


def test_track_parcel_not_found():
    result = track_parcel.invoke({"ttn": "99999999999999"})
    assert "не знайдено" in result["error"]


def test_track_parcel_rejects_bad_ttn():
    with pytest.raises(ValidationError, match="14 цифр"):
        track_parcel.invoke({"ttn": "123"})


def test_storage_fee_free_period():
    result = check_storage_fee.invoke({"ttn": TTN_FREE})
    assert result["fee_uah"] == 0


def test_storage_fee_paid_days():
    result = check_storage_fee.invoke({"ttn": TTN_PAID})
    assert result["paid_days"] == 3
    assert result["fee_uah"] == 60


def test_storage_fee_parcel_not_in_branch():
    result = check_storage_fee.invoke({"ttn": TTN_ON_THE_WAY})
    assert "не у відділенні" in result["error"]


def test_storage_fee_rejects_bad_ttn():
    with pytest.raises(ValidationError, match="14 цифр"):
        check_storage_fee.invoke({"ttn": "1111-ABC"})


def test_delivery_cost_between_cities():
    result = delivery_cost("київ", "Львів", 1.5)
    assert result["city_from"] == City.KYIV
    assert result["price_uah"] == 70


def test_delivery_cost_same_city_is_cheaper():
    assert delivery_cost("Київ", "Київ", 8)["price_uah"] == 90


def test_delivery_cost_rejects_unknown_city():
    with pytest.raises(ValidationError, match="не обслуговується"):
        delivery_cost("Київ", "Париж", 2)


def test_delivery_cost_rejects_bad_weight():
    with pytest.raises(ValidationError, match="Вага"):
        delivery_cost("Київ", "Львів", 45)
