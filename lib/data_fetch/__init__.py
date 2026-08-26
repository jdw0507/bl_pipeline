"""Reusable data fetch + dataset construction utilities.

- ohlc_yf: yfinance OHLC + share-count fetch with disk caching
- macro: VIX, MOVE, FRED macro variables
- features: per-asset technical indicators + forward returns
- dataset_builder: wide-format CSV builder with time-varying universe mask
"""
