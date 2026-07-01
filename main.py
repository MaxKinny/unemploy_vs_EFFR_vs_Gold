import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.dates as mdates
# =========================
# 1. FRED 数据
# =========================

BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="

def load_fred(series_id):
    df = pd.read_csv(BASE + series_id)
    df.columns = ["DATE", series_id]
    df["DATE"] = pd.to_datetime(df["DATE"])
    df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
    return df.set_index("DATE")


# =========================
# 2. World Bank 黄金月度数据
# =========================

def load_world_bank_gold():
    """
    World Bank Commodity Price Data, Pink Sheet, monthly.
    Gold column is usually named GOLD.
    Unit: USD per troy ounce.
    """
    url = (
        "https://thedocs.worldbank.org/en/doc/"
        "5d903e848db1d1b83e0ec8f744e55570-0350012021/"
        "related/CMO-Historical-Data-Monthly.xlsx"
    )

    raw = pd.read_excel(url, sheet_name="Monthly Prices", header=None)

    # 找到数据开始行，例如 1960M01
    first_col = raw.iloc[:, 0].astype(str)
    data_start_candidates = raw.index[
        first_col.str.match(r"^\d{4}M\d{2}$", na=False)
    ]

    if len(data_start_candidates) == 0:
        raise ValueError("没有在 World Bank Excel 中找到形如 1960M01 的月度日期行。")

    data_start = data_start_candidates[0]

    # 在数据开始前 10 行内找包含 GOLD 的表头行
    header_row = None
    for i in range(max(0, data_start - 10), data_start):
        row_values = raw.iloc[i].astype(str).str.strip().str.upper()
        if (row_values == "GOLD").any():
            header_row = i
            break

    if header_row is None:
        raise ValueError("没有在 World Bank Excel 中找到 GOLD 表头。")

    df = raw.iloc[data_start:].copy()
    df.columns = raw.iloc[header_row]

    # 第一列是日期
    date_col = df.columns[0]
    df = df.rename(columns={date_col: "DATE"})

    # 找 GOLD 列
    gold_col = None
    for col in df.columns:
        if str(col).strip().upper() == "GOLD":
            gold_col = col
            break

    if gold_col is None:
        raise ValueError("没有找到 GOLD 列。")

    df = df[["DATE", gold_col]].copy()

    df["DATE"] = (
        df["DATE"]
        .astype(str)
        .str.replace(r"^(\d{4})M(\d{2})$", r"\1-\2-01", regex=True)
    )

    df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce")
    df[gold_col] = pd.to_numeric(df[gold_col], errors="coerce")

    df = df.dropna(subset=["DATE", gold_col])
    df = df.rename(columns={gold_col: "Gold_Price_USD_per_oz"})
    df = df.set_index("DATE")

    return df


# =========================
# 3. 下载并整理数据
# =========================

# 失业率
unrate = load_fred("UNRATE")

# 联邦基金有效利率
fedfunds = load_fred("FEDFUNDS")

# 美国经济衰退指示器，1 表示衰退，0 表示非衰退
usrec = load_fred("USREC")

# 大非农：Total Nonfarm Payrolls
# 单位：千人
payems_level = load_fred("PAYEMS")

# 小非农近似口径：Total Private Payrolls
# 严格意义上的“小非农”是 ADP private payrolls。
# 这里用 BLS 的私营非农就业人数 USPRIV 作为稳定、长期、可复现的近似口径。
# 单位：千人
uspriv_level = load_fred("USPRIV")

# 月度新增就业人数 = 本月就业人数 - 上月就业人数
nfp = payems_level.diff().rename(
    columns={"PAYEMS": "Big_NFP_Change_K"}
)

private_nfp = uspriv_level.diff().rename(
    columns={"USPRIV": "Private_NFP_Change_K"}
)

# 黄金价格
try:
    gold_daily = load_fred("GOLDAMGBD228NLBM")
    gold = gold_daily.resample("MS").mean()
    gold = gold.rename(
        columns={"GOLDAMGBD228NLBM": "Gold_Price_USD_per_oz"}
    )
    gold_source = "FRED GOLDAMGBD228NLBM"
except Exception as e:
    print("FRED 黄金序列读取失败，改用 World Bank Pink Sheet 月度黄金数据。")
    print("错误信息：", repr(e))
    gold = load_world_bank_gold()
    gold_source = "World Bank Pink Sheet GOLD"


# =========================
# 4. 对齐时间范围
# =========================

start = pd.Timestamp("1968-01-01")

end = min(
    unrate.dropna().index.max(),
    fedfunds.dropna().index.max(),
    usrec.dropna().index.max(),
    gold.dropna().index.max(),
    nfp.dropna().index.max(),
    private_nfp.dropna().index.max(),
)

unrate = unrate.loc[start:end]
fedfunds = fedfunds.loc[start:end]
usrec = usrec.loc[start:end]
gold = gold.loc[start:end]
nfp = nfp.loc[start:end]
private_nfp = private_nfp.loc[start:end]


# =========================
# 5. 画衰退阴影
# =========================

def shade_recessions(ax, rec_df):
    rec = rec_df.iloc[:, 0].fillna(0).astype(int)

    in_rec = False
    rec_start = None

    for dt, val in rec.items():
        dt_py = dt.to_pydatetime()

        if val == 1 and not in_rec:
            rec_start = dt_py
            in_rec = True
        elif val == 0 and in_rec:
            ax.axvspan(rec_start, dt_py, alpha=0.15)
            in_rec = False

    if in_rec:
        ax.axvspan(rec_start, rec.index.max().to_pydatetime(), alpha=0.15)


def plot_series(ax, df, col, linewidth=1.8):
    x = df.index.to_pydatetime()
    y = df[col].to_numpy()
    ax.plot(x, y, linewidth=linewidth)


# =========================
# 6. 画图
# =========================

fig, axes = plt.subplots(4, 1, figsize=(16, 15), sharex=True)

# -------------------------
# 6.1 失业率
# -------------------------

plot_series(axes[0], unrate, "UNRATE")
shade_recessions(axes[0], usrec)

axes[0].set_title(
    "U.S. Unemployment Rate, Fed Funds Rate, Nonfarm Payrolls, and Gold Price (1968–2026)",
    fontsize=15
)
axes[0].set_ylabel("Unemployment Rate (%)")
axes[0].grid(True, alpha=0.3)


# -------------------------
# 6.2 联邦基金利率
# -------------------------

plot_series(axes[1], fedfunds, "FEDFUNDS")
shade_recessions(axes[1], usrec)

axes[1].set_ylabel("Fed Funds Rate (%)")
axes[1].grid(True, alpha=0.3)


# -------------------------
# 6.3 大小非农
# -------------------------

x_big = nfp.index.to_pydatetime()
y_big = nfp["Big_NFP_Change_K"].to_numpy()

x_private = private_nfp.index.to_pydatetime()
y_private = private_nfp["Private_NFP_Change_K"].to_numpy()

axes[2].bar(
    x_big,
    y_big,
    width=20,
    alpha=0.55,
    label="Big NFP: Total Nonfarm Payrolls MoM"
)

axes[2].plot(
    x_private,
    y_private,
    linewidth=1.4,
    label="Private Payrolls MoM, proxy for small NFP"
)

shade_recessions(axes[2], usrec)

axes[2].axhline(0, linewidth=1)

# 非农有正有负，不能用普通 log，要用 symlog
axes[2].set_yscale("symlog", linthresh=100)

axes[2].set_ylabel("Monthly Change\n(thousand persons, symlog)")
axes[2].grid(True, alpha=0.3)
axes[2].legend(fontsize=9)

# 可选：如果想削弱 2020 年极端值的压缩效果，可以打开
# axes[2].set_ylim(-3000, 3000)

# 疫情期间 2020 年非农数据极端异常，会压扁其他年份。
# 需要观察长期普通周期时，可以打开下面这一行。
# axes[2].set_ylim(-1000, 1000)

# -------------------------
# 6.4 黄金价格
# -------------------------

plot_series(axes[3], gold, "Gold_Price_USD_per_oz")
shade_recessions(axes[3], usrec)

axes[3].set_yscale("log")
axes[3].set_ylabel("Gold Price\nUSD/oz, log")
axes[3].set_xlabel("Year")
axes[3].grid(True, alpha=0.3)


# =========================
# 7. 标注 1971 尼克松冲击
# =========================

nixon_date = pd.Timestamp("1971-08-15").to_pydatetime()

axes[3].axvline(nixon_date, linestyle="--", linewidth=1)

axes[3].annotate(
    "1971 Nixon Shock\nend of dollar-gold convertibility",
    xy=(
        nixon_date,
        gold["Gold_Price_USD_per_oz"].dropna().min() * 1.4
    ),
    xytext=(
        pd.Timestamp("1975-01-01").to_pydatetime(),
        gold["Gold_Price_USD_per_oz"].dropna().min() * 2.3
    ),
    arrowprops=dict(arrowstyle="->", linewidth=1),
    fontsize=9,
)

# =========================
# 横坐标年份刻度加密
# =========================

for ax in axes:
    # 主刻度：每 2 年一个标签
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # 次刻度：每 1 年一个小刻度
    ax.xaxis.set_minor_locator(mdates.YearLocator(1))

    ax.tick_params(axis="x", which="major", labelsize=8)
    ax.tick_params(axis="x", which="minor", length=3)

# 只显示最下面一幅图的横坐标标签，因为 sharex=True
axes[-1].tick_params(axis="x", rotation=45)

for label in axes[-1].get_xticklabels():
    label.set_horizontalalignment("right")

# =========================
# 8. 保存图像和数据
# =========================

plt.tight_layout()

out_png = Path("us_unemployment_fedfunds_nfp_gold_1968_2026.png")
out_csv = Path("us_unemployment_fedfunds_nfp_gold_1968_2026.csv")

plt.savefig(out_png, dpi=220, bbox_inches="tight")
plt.show()


# =========================
# 9. 输出合并数据
# =========================

combined = pd.concat(
    [
        unrate.rename(columns={"UNRATE": "Unemployment_Rate"}),
        fedfunds.rename(columns={"FEDFUNDS": "Fed_Funds_Effective_Rate"}),
        nfp,
        private_nfp,
        gold,
        usrec.rename(columns={"USREC": "US_Recession_Indicator"}),
    ],
    axis=1
)

combined.to_csv(out_csv, index_label="DATE")

print("图已保存：", out_png.resolve())
print("数据已保存：", out_csv.resolve())
print("黄金数据来源：", gold_source)
print("共同时间范围：", start.date(), "到", end.date())