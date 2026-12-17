# Группировка - рабочая гипотеза для демонстрации двухэтапного подхода.
# При наличии утвержденной климатической классификации замените метки.
CITY_TO_CLIMATE = {
    "Москва": "continental",
    "Благовещенск": "continental",
    "Санкт-Петербург": "cool_maritime",
    "Находка": "cool_maritime",
    "Сочи": "warm_coastal",
    "Геленджик": "warm_coastal",
}
CITIES = list(CITY_TO_CLIMATE)
FEATURES = [
    "temperature_2m", "relative_humidity_2m", "precipitation", "rain",
    "snowfall", "weathercode", "wind_speed_10m", "surface_pressure"
]
TARGET = "temperature_2m"
FREQ = "D"                 # исходные часовые данные приводим к суточным
WINDOW_DAYS = 30
HORIZON_DAYS = 30
RANDOM_STATE = 42
