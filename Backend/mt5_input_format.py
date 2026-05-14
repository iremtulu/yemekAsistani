"""mT5 egitim ve inference icin ortak girdi formati."""

from __future__ import annotations

from typing import Union


Number = Union[int, float, str]


def _safe_number(value: Number, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def format_macro(value: Number) -> str:
    number = _safe_number(value)
    if number.is_integer():
        return str(int(number))
    return str(number).rstrip("0").rstrip(".")


def format_calorie(value: Number) -> str:
    number = _safe_number(value)
    if number.is_integer():
        return str(int(number))
    return format_macro(number)


def build_mt5_input(
    intent: str,
    *,
    yemek: str,
    kalori_100g: Number,
    protein: Number,
    yag: Number,
    karbonhidrat: Number,
    soru: str,
) -> str:
    return (
        f"intent: {intent.strip()}\n"
        f"yemek: {yemek.strip()}\n"
        f"kalori_100g: {format_calorie(kalori_100g)}\n"
        f"protein: {format_macro(protein)}\n"
        f"yag: {format_macro(yag)}\n"
        f"karbonhidrat: {format_macro(karbonhidrat)}\n"
        f"\n"
        f"soru:\n"
        f"{soru.strip()}"
    )


def build_mt5_explanation_prompt(rag_output: str, question: str) -> str:
    return (
        "Sen bir Turk beslenme asistanisin.\n"
        "Sadece aciklama yap, sayilari tekrar etme.\n"
        "\n"
        "VERI:\n"
        f"{rag_output.strip()}\n"
        "\n"
        "SORU:\n"
        f"{question.strip()}"
    )


def build_mt5_comment_prompt(
    intent: str,
    *,
    yemek: str,
    kalori_100g: Number,
    protein: Number,
    yag: Number,
    karbonhidrat: Number,
    soru: str,
) -> str:
    rag_output = (
        f"dish_name: {yemek.strip()} | calories: {format_calorie(kalori_100g)} | "
        f"protein: {format_macro(protein)} | fat: {format_macro(yag)} | "
        f"carb: {format_macro(karbonhidrat)}"
    )
    return build_mt5_explanation_prompt(rag_output, soru)
