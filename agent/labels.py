"""Arabic labels for cities, sectors and dates, shared by the rules and the review screen."""
import pandas as pd

NAMES = {
    "Makkah": "مكة", "Riyadh": "الرياض", "Jeddah": "جدة", "Dammam": "الدمام", "Khobar": "الخبر", "Madina": "المدينة",
    "Abha": "أبها", "Buraidah": "بريدة", "Hail": "حائل", "Tabouk": "تبوك", "Other": "مدن أخرى", "Others": "مدن أخرى (الجديدة)",
    "Ahad-Almasarha": "أحد المسارحة", "Al-Badaea": "البدائع", "Al-Majma'a": "المجمعة", "Al-Rass": "الرس",
    "Mahayel": "محايل", "Rafha": "رفحاء", "Sabya": "صبيا", "Wadil-Dawaser": "وادي الدواسر",
    "Beverage and Food": "الأغذية والمشروبات", "Clothing and Footwear": "الملابس والأحذية",
    "Construction & Building Materials": "مواد البناء", "Education": "التعليم", "Electronic & Electric Devices": "الأجهزة الإلكترونية",
    "Furniture": "الأثاث", "Gas Stations": "محطات الوقود", "Health": "الصحة", "Hotels": "الفنادق", "Jewelry": "المجوهرات",
    "Miscellaneous Goods and Services": "سلع وخدمات متنوعة", "Public Utilities": "المرافق العامة",
    "Recreation and Culture": "الترفيه والثقافة", "Restaurants & Café": "المطاعم والمقاهي",
    "Telecommunication": "الاتصالات", "Transportation": "النقل",
}
AR_MONTHS = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"]


def ar(name: str) -> str:
    return NAMES.get(name, name)


def ar_date(d) -> str:
    d = pd.Timestamp(d)
    return f"{d.day} {AR_MONTHS[d.month - 1]} {d.year}"


