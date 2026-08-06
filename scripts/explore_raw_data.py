"""Stage 1 diagnostic: load the raw CSV and print shape/dtype/missing/time-range
info to inform the temporal split point. Read-only exploration, no writes."""
import pandas as pd

RAW_PATH = "data/reviews_fact10.csv"

df = pd.read_csv(RAW_PATH)

print("=" * 60)
print("1. 基本形状与列信息")
print("=" * 60)
print(f"总行数: {len(df)}")
print(f"列名: {list(df.columns)}")
print()
print("每列 dtype:")
print(df.dtypes)
print()
print("每列缺失值数量:")
print(df.isna().sum())

print()
print("=" * 60)
print("2. 关键规模")
print("=" * 60)
print(f"唯一用户数 (UserId): {df['UserId'].nunique()}")
print(f"唯一物品数 (product_id): {df['product_id'].nunique()}")
print(f"总交互数（行数）: {len(df)}")

print()
print("=" * 60)
print("3. Time 字段分布")
print("=" * 60)
dt = pd.to_datetime(df["Time"], unit="s")
print(f"最早时间: {dt.min()}")
print(f"最晚时间: {dt.max()}")
print()
print("按年份的交互数量分布:")
year_counts = dt.dt.year.value_counts().sort_index()
for year, count in year_counts.items():
    pct = count / len(df) * 100
    print(f"  {year}: {count:>8} ({pct:5.2f}%)")
