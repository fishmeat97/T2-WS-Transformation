import streamlit as st
import pandas as pd
import re
import os, io


def normalize_key(series: pd.Series) -> pd.Series:
    s = pd.Series(series, copy=False).astype("string[python]").fillna("")
    return (
        s.str.replace("\u00A0", "", regex=False)
         .str.replace("\u2007", "", regex=False)
         .str.replace("\u202F", "", regex=False)
         .str.replace("\u3000", "", regex=False)
         .str.strip()
         .str.replace(r"\.0+$", "", regex=True)
         .str.upper()
    )


def safe_groupby_sum(df: pd.DataFrame, group_keys, value_column: str) -> pd.DataFrame:
    """Aggregate quantities without dropping rows that have no mapping result."""
    protected = protect_unmapped_values(df)

    missing = [c for c in [*group_keys, value_column] if c not in protected.columns]
    if missing:
        raise ValueError(
            "Safe aggregation is missing required columns: " + ", ".join(missing)
        )

    # pandas groupby normally drops groups containing NaN. Mapping-result and
    # descriptive columns are converted to blank strings so customer/SKU rows
    # remain visible even when both mappings fail.
    for column in group_keys:
        if (
            pd.api.types.is_object_dtype(protected[column])
            or pd.api.types.is_string_dtype(protected[column])
        ):
            protected[column] = protected[column].fillna("").astype(str).str.strip()

    protected[value_column] = pd.to_numeric(
        protected[value_column], errors="coerce"
    ).fillna(0)

    return (
        protected.groupby(group_keys, as_index=False, dropna=False)[value_column]
        .sum()
    )


# ============================================================
# Global Transaction Row Protection
# Currently used by:
# - 30020177 富為MM(甲揚)
# - 30030061 合歡 OFF
# ============================================================

TRANSACTION_SUMMARY_KEYWORDS = [
    "小計",
    "合計",
    "總計",
    "台幣合計",
    "本頁合計",
    "累計",
    "數量合計",
    "金額合計",
    "總金額",
    "總數",
    "TOTAL",
    "SUBTOTAL",
    "GRAND TOTAL",
]


def is_summary_text(value) -> bool:
    if pd.isna(value):
        return False

    text = (
        str(value)
        .strip()
        .upper()
        .replace("\u3000", "")
        .replace("\xa0", "")
        .replace(" ", "")
        .replace("：", ":")
    )

    if not text:
        return False

    return any(
        keyword.replace(" ", "").upper() in text
        for keyword in TRANSACTION_SUMMARY_KEYWORDS
    )


def protect_transaction_rows(
    df,
    quantity_col,
    text_cols=None,
    customer_code_col=None,
    customer_name_col=None,
    product_code_col=None,
    require_customer=False,
    require_product=False,
):
    """
    Remove subtotal / total / invalid transaction rows.
    """

    if df is None or df.empty:
        return df

    out = df.copy()

    # --------------------------------------------------------
    # 1) Remove subtotal / total rows
    # --------------------------------------------------------
    text_cols = text_cols or []

    summary_mask = pd.Series(
        False,
        index=out.index
    )

    for col in text_cols:
        if col in out.columns:
            summary_mask = (
                summary_mask
                | out[col].apply(is_summary_text)
            )

    out = out[
        ~summary_mask
    ].copy()

    # --------------------------------------------------------
    # 2) Quantity must be numeric
    # --------------------------------------------------------
    if quantity_col in out.columns:

        out[quantity_col] = pd.to_numeric(
            out[quantity_col],
            errors="coerce"
        )

        out = out[
            out[quantity_col].notna()
        ].copy()

        out = out[
            out[quantity_col] != 0
        ].copy()

    # --------------------------------------------------------
    # 3) Customer validation
    # At least customer code OR customer name must exist
    # --------------------------------------------------------
    if require_customer:

        customer_valid = pd.Series(
            False,
            index=out.index
        )

        if (
            customer_code_col
            and customer_code_col in out.columns
        ):
            customer_valid = (
                customer_valid
                | out[customer_code_col]
                .fillna("")
                .astype(str)
                .str.strip()
                .ne("")
            )

        if (
            customer_name_col
            and customer_name_col in out.columns
        ):
            customer_valid = (
                customer_valid
                | out[customer_name_col]
                .fillna("")
                .astype(str)
                .str.strip()
                .ne("")
            )

        out = out[
            customer_valid
        ].copy()

    # --------------------------------------------------------
    # 4) Product must exist
    # --------------------------------------------------------
    if (
        require_product
        and product_code_col
        and product_code_col in out.columns
    ):

        out = out[
            out[product_code_col]
            .fillna("")
            .astype(str)
            .str.strip()
            .ne("")
        ].copy()

    return out.reset_index(drop=True)


def safe_drop_duplicates(df: pd.DataFrame, subset) -> pd.DataFrame:
    """De-duplicate rows while retaining distinct records with failed mappings."""
    protected = protect_unmapped_values(df)
    protected_keys = list(subset)

    # Older branches used mapped CustomerCode in the duplicate key. When that
    # value is blank/NaN, distinct customers could otherwise collapse. Add all
    # available source/descriptive fallbacks to keep those records separate.
    fallback_columns = [
        "CustomerCode_ext",
        "OriginalCustomerCode",
        "Outlet Code",
        "CustomerName",
        "Customer Name",
        "Outlet Name",
        "PRT_Product_Code",
        "PRT Product Code",
        "ProductName",
        "Product Name",
    ]

    for column in fallback_columns:
        if column in protected.columns and column not in protected_keys:
            protected_keys.append(column)

    for column in protected_keys:
        if (
            pd.api.types.is_object_dtype(protected[column])
            or pd.api.types.is_string_dtype(protected[column])
        ):
            protected[column] = protected[column].fillna("").astype(str).str.strip()

    return protected.drop_duplicates(
        subset=protected_keys,
        keep="first",
    ).reset_index(drop=True)


def protect_unmapped_values(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise missing mapping results as blanks before preview/export."""
    protected = df.copy()
    mapping_columns = [
        "CustomerCode",
        "Customer Code",
        "PRT_Product_Code",
        "PRT Product Code",
    ]

    for column in mapping_columns:
        if column in protected.columns:
            protected[column] = (
                protected[column].fillna("").astype(str).str.strip()
            )

    return protected


def show_mapping_preview(df: pd.DataFrame, max_rows=None) -> None:
    """Display a transformation preview with consistent mapping diagnostics."""
    if not isinstance(df, pd.DataFrame):
        st.dataframe(df, use_container_width=True)
        return

    preview = df.copy()
    customer_candidates = [
        "CustomerCode", "Customer Code", "PRT Customer Code"
    ]
    sku_candidates = [
        "PRT_Product_Code", "PRT Product Code", "SKU Code"
    ]
    customer_column = next(
        (column for column in customer_candidates if column in preview.columns),
        None,
    )
    sku_column = next(
        (column for column in sku_candidates if column in preview.columns),
        None,
    )

    # Some legacy branches have no standard mapping columns. Preserve their
    # original preview rather than guessing by column position.
    if customer_column is None or sku_column is None:
        display_df = preview.head(max_rows) if max_rows else preview
        st.dataframe(display_df, use_container_width=True)
        st.caption(
            "Mapping status is unavailable because this branch does not expose "
            "standard customer and SKU mapping columns."
        )
        return

    def missing_mapping(series: pd.Series) -> pd.Series:
        cleaned = series.fillna("").astype(str).str.strip().str.lower()
        return cleaned.isin(["", "nan", "none", "<na>", "nat"])

    customer_unmapped = missing_mapping(preview[customer_column])
    sku_unmapped = missing_mapping(preview[sku_column])
    both_unmapped = customer_unmapped & sku_unmapped

    preview["CustomerMappingStatus"] = customer_unmapped.map(
        {True: "Unmapped", False: "Mapped"}
    )
    preview["SKUMappingStatus"] = sku_unmapped.map(
        {True: "Unmapped", False: "Mapped"}
    )
    preview["OverallMappingStatus"] = "Fully Mapped"
    preview.loc[
        customer_unmapped & ~sku_unmapped, "OverallMappingStatus"
    ] = "Customer Unmapped"
    preview.loc[
        ~customer_unmapped & sku_unmapped, "OverallMappingStatus"
    ] = "SKU Unmapped"
    preview.loc[
        both_unmapped, "OverallMappingStatus"
    ] = "Customer and SKU Unmapped"

    display_df = preview.head(max_rows) if max_rows else preview
    st.dataframe(display_df, use_container_width=True)

    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("Total Rows", len(preview))
    metric2.metric("Unmapped Customers", int(customer_unmapped.sum()))
    metric3.metric("Unmapped SKUs", int(sku_unmapped.sum()))
    metric4.metric("Both Unmapped", int(both_unmapped.sum()))

    name_candidates = [
        "CustomerName", "Customer Name", "Outlet Name"
    ]
    raw_customer_candidates = [
        "OriginalCustomerCode", "CustomerCode_ext", "Outlet Code"
    ]
    product_candidates = [
        "ProductCode", "Product Code"
    ]
    product_name_candidates = [
        "ProductName", "Product Name"
    ]
    context_candidates = ["Date", "Month", "Sheet", "Quantity", "Number of Bottles"]

    def existing_columns(candidates):
        return [column for column in candidates if column in preview.columns]

    customer_detail_columns = list(dict.fromkeys(
        existing_columns(raw_customer_candidates)
        + [customer_column]
        + existing_columns(name_candidates)
        + existing_columns(context_candidates)
    ))
    sku_detail_columns = list(dict.fromkeys(
        [sku_column]
        + existing_columns(product_candidates)
        + existing_columns(product_name_candidates)
        + existing_columns(context_candidates)
    ))
    both_detail_columns = list(dict.fromkeys(
        existing_columns(raw_customer_candidates)
        + [customer_column]
        + existing_columns(name_candidates)
        + [sku_column]
        + existing_columns(product_candidates)
        + existing_columns(product_name_candidates)
        + existing_columns(context_candidates)
    ))

    with st.expander(
        "⚠️ Unmapped Customer Details",
        expanded=bool(customer_unmapped.any()),
    ):
        details = preview.loc[
            customer_unmapped, customer_detail_columns
        ].drop_duplicates().reset_index(drop=True)
        if details.empty:
            st.success("All customers are mapped.")
        else:
            st.dataframe(details, use_container_width=True)

    with st.expander(
        "⚠️ Unmapped SKU Details",
        expanded=bool(sku_unmapped.any()),
    ):
        details = preview.loc[
            sku_unmapped, sku_detail_columns
        ].drop_duplicates().reset_index(drop=True)
        if details.empty:
            st.success("All SKUs are mapped.")
        else:
            st.dataframe(details, use_container_width=True)

    with st.expander(
        "🚨 Customer and SKU Both Unmapped",
        expanded=bool(both_unmapped.any()),
    ):
        details = preview.loc[
            both_unmapped, both_detail_columns
        ].reset_index(drop=True)
        if details.empty:
            st.success("No rows have both customer and SKU unmapped.")
        else:
            st.warning(
                f"{len(details)} rows have both mappings missing. "
                "These rows remain in the processed output."
            )
            st.dataframe(details, use_container_width=True)

# 20260422 Wayne Wang: Updated mapping logic across all customer branches to use composite keys
# [Customer/Product Code]|[Customer Group Code] instead of drop_duplicates to prevent unmapped records
# Added customer group filtering to ensure only relevant mappings are used per branch

# ---------- Persist across reruns (optional) ----------
_PERSIST_PATH = "data/mapping.xlsx"

# preload saved mapping once per session
if "_mapping_init" not in st.session_state:
    if os.path.exists(_PERSIST_PATH):
        with open(_PERSIST_PATH, "rb") as f:
            st.session_state["_mapping_bytes"] = f.read()
            st.session_state["_mapping_name"] = "mapping.xlsx"
            st.session_state["_have_mapping"] = True
    st.session_state["_mapping_init"] = True

# sidebar controls
with st.sidebar:
    st.checkbox("Remember mapping between runs", value=True, key="_persist_mapping")
    if st.button("Clear saved mapping"):
        st.session_state.pop("_mapping_bytes", None)
        st.session_state.pop("_mapping_name", None)
        st.session_state["_have_mapping"] = False
        try:
            os.remove(_PERSIST_PATH)
        except FileNotFoundError:
            pass
        st.success("Cleared saved mapping.")

# ---------- Monkey patch ----------
_orig_file_uploader = st.file_uploader

class _MemoryUpload(io.BytesIO):
    def __init__(self, data: bytes, name="mapping.xlsx",
                 type_="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"):
        super().__init__(data)
        self.name = name
        self.type = type_
        self.size = len(data)

def _file_uploader_with_memory(label, *args, **kwargs):
    key = kwargs.get("key", "")
    is_mapping = ("mapping" in str(label).lower()) or ("mapping" in str(key).lower())

    up = _orig_file_uploader(label, *args, **kwargs)

    # If this is the mapping uploader and a new file arrived: save + (optionally) persist
    if is_mapping and up is not None:
        data = up.read()
        st.session_state["_mapping_bytes"] = data
        st.session_state["_mapping_name"] = getattr(up, "name", "mapping.xlsx")
        st.session_state["_have_mapping"] = True
        if st.session_state.get("_persist_mapping", False):
            os.makedirs(os.path.dirname(_PERSIST_PATH), exist_ok=True)
            with open(_PERSIST_PATH, "wb") as f:
                f.write(data)
        return _MemoryUpload(st.session_state["_mapping_bytes"], name=st.session_state["_mapping_name"])

    # If this is the mapping uploader and nothing was uploaded this run, but we have it cached: return it
    if is_mapping and st.session_state.get("_have_mapping"):
        return _MemoryUpload(st.session_state["_mapping_bytes"], name=st.session_state.get("_mapping_name", "mapping.xlsx"))

    # Otherwise, behave like normal
    return up

st.file_uploader = _file_uploader_with_memory

# Streamlit app title
st.title("📊 T2 WS Transformations")
st.write("Upload an Excel file and choose the transformation format.")


# Select transformation format
transformation_choice = st.selectbox("Select Transformation Format:", ["30010008 利多吉", "30010010 酒倉盛豐行", "30010013 酒田", "30010017 正興(振興)", "30010031 廣茂隆(八條)", "30010059 誠邦有限公司", "30010061 向日葵", "30010085 宏酒樽 (夜)", "30010154 亨玖", 
                                                                       "30010176 振泰 ON", "30010185 瑞星翰德(夜點)", "30010199 振泰 OFF", "30010203 宏酒樽 (日)", "30010225 連大立", "30010315 圳程", "30010316 大倉捷", "30020016 日嵩", "30020023 松勇ON", "30020027 榮好(實儀)", "30020076 酒國英豪", 
                                                                       "30020145 鏵錡", "30020177 富為MM(甲揚)", "30020180 暐倫 OFF", "30020203 玄星 OFF", "30020216 久悅貿易", "30030010 信禕", "30030021 合歡 ON", "30030061 合歡 OFF", "30030076 裕陞（分月）", "30030083 東瀛", "30030084 華恩", "30030088 九久", 
                                                                       "30030094 和易 ON", "30030105 上景", "30030106 明輝", "33001422 和易 OFF", "33010499 客尼亞客"])


if transformation_choice == "30010085 宏酒樽 (夜)":
    raw_data_file = st.file_uploader("Upload Raw Sales Data", type=["xlsx"], key="new_raw")
    mapping_file = st.file_uploader("Upload Mapping File", type=["xlsx"], key="new_mapping")
    
    if raw_data_file is not None and mapping_file is not None:
        # Find the sheet that contains "夜" in the name
        xls = pd.ExcelFile(raw_data_file)
        sheet_name = next((sheet for sheet in xls.sheet_names if "夜" in sheet), None)

        if sheet_name:
            df_raw = xls.parse(sheet_name)
            
            sheets_mapping = pd.ExcelFile(mapping_file).sheet_names  
            dfs_mapping = {sheet: pd.read_excel(mapping_file, sheet_name=sheet) for sheet in sheets_mapping}
            
            df_transformed = df_raw.iloc[:, [1, 2, 3, 4, 5, 6]].copy()
            df_transformed.columns = ["Date", "Outlet Code", "Outlet Name", "Product Code", "Product Name", "Number of Bottles"]
            
            # Add fixed columns
            df_transformed.insert(0, "Column1", "INV")
            df_transformed.insert(1, "Column2", "U")
            df_transformed.insert(2, "Column3", "30010085")
            df_transformed.insert(3, "Column4", "宏酒樽 ON")
            
            df_transformed["Date"] = pd.to_datetime(df_transformed["Date"]).dt.strftime('%Y%m%d')
            
            # ✅ Map product codes using Composite Key (Product + Customer)
            df_sku_mapping = dfs_mapping["SKU Mapping"]
            df_sku_mapping = df_sku_mapping[["ASI_CRM_Offtake_Product__c", "ASI_CRM_SKU_Code__c", "ASI_CRM_Mapping_Cust_Code__c"]]
            df_sku_mapping['Prod_CompositeKey'] = (
                normalize_key(df_sku_mapping['ASI_CRM_Offtake_Product__c']) + '|' + normalize_key(df_sku_mapping['ASI_CRM_Mapping_Cust_Code__c'])
            )
            
            df_transformed['Prod_CompositeKey'] = (
                normalize_key(df_transformed['Product Code']) + '|' + '30010085'
            )
            
            df_transformed = df_transformed.merge(
                df_sku_mapping[['Prod_CompositeKey', 'ASI_CRM_SKU_Code__c']],
                on='Prod_CompositeKey',
                how='left'
            )
            
            df_transformed.rename(columns={"ASI_CRM_SKU_Code__c": "SKU Code"}, inplace=True)
            df_transformed.drop(columns=['Prod_CompositeKey'], inplace=True)
            
            # ✅ Fix Outlet Code Mapping Issue ✅
            df_transformed["Outlet Code"] = df_transformed["Outlet Code"].astype(str)

            # Optional replacement only if values are dates (skip if not needed)
            df_transformed["Outlet Code"] = df_transformed["Outlet Code"].replace({
                "2024-05-01 00:00:00": "5月1日",
                "2024-07-01 00:00:00": "7月1日",
                "2024-07-02 00:00:00": "07-02"
            })
            
            # ✅ Customer Mapping using Composite Key (Customer + Customer)
            df_customer_mapping = dfs_mapping["Customer Mapping"]
            df_customer_mapping = df_customer_mapping[
                normalize_key(df_customer_mapping["ASI_CRM_Mapping_Cust_No__c"]) == "30010085"
            ][["ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", "ASI_CRM_Mapping_Cust_No__c"]]
            df_customer_mapping['Cust_CompositeKey'] = (
                normalize_key(df_customer_mapping['ASI_CRM_Offtake_Customer_No__c']) + '|' + normalize_key(df_customer_mapping['ASI_CRM_Mapping_Cust_No__c'])
            )
            df_customer_mapping = df_customer_mapping.drop_duplicates(subset='Cust_CompositeKey')
            
            df_transformed['Cust_CompositeKey'] = (
                normalize_key(df_transformed['Outlet Code']) + '|' + '30010085'
            )
            
            df_transformed = df_transformed.merge(
                df_customer_mapping[['Cust_CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c']],
                on='Cust_CompositeKey',
                how='left'
            )
            
            df_transformed.rename(columns={"ASI_CRM_JDE_Cust_No_Formula__c": "PRT Customer Code"}, inplace=True)
            df_transformed.drop(columns=['Cust_CompositeKey', "Outlet Code"], inplace=True)
            
            # Reorder the columns
            column_order = ["Column1", "Column2", "Column3", "Column4", "PRT Customer Code", "Outlet Name", "Date", "SKU Code", "Product Code", "Product Name", "Number of Bottles"]
            df_transformed = df_transformed[column_order]

            # Preview data in Streamlit
            st.write("✅ Processed Data Preview:")
            show_mapping_preview(df_transformed)
            
            # Export without headers
            output_filename = "30010085 transformation.xlsx"
            df_transformed.to_excel(output_filename, index=False, header=False)
            
            with open(output_filename, "rb") as f:
                st.download_button(label="📥 Download Processed File", data=f, file_name=output_filename)

elif transformation_choice == "30010203 宏酒樽 (日)":
    raw_data_file = st.file_uploader("Upload Raw Sales Data", type=["xlsx"], key="new_raw")
    mapping_file = st.file_uploader("Upload Mapping File", type=["xlsx"], key="new_mapping")
    
    if raw_data_file is not None and mapping_file is not None:
        # Find the sheet that contains "日" in the name
        xls = pd.ExcelFile(raw_data_file)
        sheet_name = next((sheet for sheet in xls.sheet_names if "日" in sheet), None)

        if sheet_name:
            df_raw = xls.parse(sheet_name)
            
            sheets_mapping = pd.ExcelFile(mapping_file).sheet_names  
            dfs_mapping = {sheet: pd.read_excel(mapping_file, sheet_name=sheet) for sheet in sheets_mapping}
            
            df_transformed = df_raw.iloc[:, [1, 2, 3, 4, 5, 6]].copy()
            df_transformed.columns = ["Date", "Outlet Code", "Outlet Name", "Product Code", "Product Name", "Number of Bottles"]
            
            # Add fixed columns
            df_transformed.insert(0, "Column1", "INV")
            df_transformed.insert(1, "Column2", "U")
            df_transformed.insert(2, "Column3", "30010203")
            df_transformed.insert(3, "Column4", "宏酒樽 OFF")
            
            df_transformed["Date"] = pd.to_datetime(df_transformed["Date"]).dt.strftime('%Y%m%d')
            
            # ✅ Map product codes using Composite Key (Product + Customer)
            df_sku_mapping = dfs_mapping["SKU Mapping"]
            df_sku_mapping = df_sku_mapping[["ASI_CRM_Offtake_Product__c", "ASI_CRM_SKU_Code__c", "ASI_CRM_Mapping_Cust_Code__c"]]

            # Clean and normalize SKU columns
            df_transformed["Product Code"] = df_transformed["Product Code"].astype(str).str.strip().str.upper()
            df_sku_mapping["ASI_CRM_Offtake_Product__c"] = df_sku_mapping["ASI_CRM_Offtake_Product__c"].astype(str).str.strip().str.upper()
            
            df_sku_mapping['Prod_CompositeKey'] = (
                normalize_key(df_sku_mapping['ASI_CRM_Offtake_Product__c']) + '|' + normalize_key(df_sku_mapping['ASI_CRM_Mapping_Cust_Code__c'])
            )
            df_sku_mapping = df_sku_mapping.drop_duplicates(subset='Prod_CompositeKey')
            
            df_transformed['Prod_CompositeKey'] = (
                normalize_key(df_transformed['Product Code']) + '|' + '30010203'
            )

            df_transformed = df_transformed.merge(
                df_sku_mapping[['Prod_CompositeKey', 'ASI_CRM_SKU_Code__c']],
                on='Prod_CompositeKey',
                how='left'
            )
            
            df_transformed.rename(columns={"ASI_CRM_SKU_Code__c": "SKU Code"}, inplace=True)
            df_transformed.drop(columns=['Prod_CompositeKey'], inplace=True)
            
            # ✅ Fix Outlet Code Mapping Issue ✅
            df_transformed["Outlet Code"] = df_transformed["Outlet Code"].astype(str)

            # Optional replacement only if values are dates (skip if not needed)
            df_transformed["Outlet Code"] = df_transformed["Outlet Code"].replace({
                "2024-05-01 00:00:00": "5月1日",
                "2024-07-01 00:00:00": "7月1日",
                "2024-07-02 00:00:00": "07-02"
            })
            
            # ✅ Customer Mapping using Composite Key (Customer + Customer)
            df_customer_mapping = dfs_mapping["Customer Mapping"]
            df_customer_mapping = df_customer_mapping[
                normalize_key(df_customer_mapping["ASI_CRM_Mapping_Cust_No__c"]) == "30010203"
            ][["ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", "ASI_CRM_Mapping_Cust_No__c"]]
            df_customer_mapping['Cust_CompositeKey'] = (
                normalize_key(df_customer_mapping['ASI_CRM_Offtake_Customer_No__c']) + '|' + normalize_key(df_customer_mapping['ASI_CRM_Mapping_Cust_No__c'])
            )
            df_customer_mapping = df_customer_mapping.drop_duplicates(subset='Cust_CompositeKey')
            
            df_transformed['Cust_CompositeKey'] = (
                normalize_key(df_transformed['Outlet Code']) + '|' + '30010203'
            )
            
            df_transformed = df_transformed.merge(
                df_customer_mapping[['Cust_CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c']],
                on='Cust_CompositeKey',
                how='left'
            )
            
            df_transformed.rename(columns={"ASI_CRM_JDE_Cust_No_Formula__c": "PRT Customer Code"}, inplace=True)
            df_transformed.drop(columns=['Cust_CompositeKey', "Outlet Code"], inplace=True)
            
            # Reorder the columns
            column_order = ["Column1", "Column2", "Column3", "Column4", "PRT Customer Code", "Outlet Name", "Date", "SKU Code", "Product Code", "Product Name", "Number of Bottles"]
            df_transformed = df_transformed[column_order]

            # Preview data in Streamlit
            st.write("✅ Processed Data Preview:")
            show_mapping_preview(df_transformed)
            
            # Export without headers
            output_filename = "30010203 transformation.xlsx"
            df_transformed.to_excel(output_filename, index=False, header=False)
            
            with open(output_filename, "rb") as f:
                st.download_button(label="📥 Download Processed File", data=f, file_name=output_filename)

elif transformation_choice == "30010061 向日葵":
    uploaded_file = st.file_uploader("Upload Raw Sales Data", type=["xlsx"], key="sunflower_raw")
    mapping_file = st.file_uploader("Upload Mapping File", type=["xlsx"], key="sunflower_mapping")

    if uploaded_file is not None and mapping_file is not None:
        df = pd.read_excel(uploaded_file, header=None)

        # Create an empty list to store the extracted data
        data = []

        # Initialize variables to hold the current customer name, code, and date
        current_customer = None
        current_customer_code = None
        current_date = None

        # Start processing from row 8 (index 7)
        for i in range(7, len(df)):
            row = df.iloc[i]

            if isinstance(row[0], str) and '客戶名稱' in row[0]:
                cleaned_text = re.sub(r'[\u200b\ufeff]', '', row[0]).strip()
                match = re.search(r'客戶編號[:：]\s*([\d\-]+).*客戶名稱[:：]\s*(.*)', cleaned_text)
                if match:
                    current_customer_code = match.group(1).strip()
                    current_customer = match.group(2).strip()

            if isinstance(row[0], str) and re.match(r'\d{3}/\d{2}/\d{2}', row[0]):
                year, month, day = map(int, row[0].split('/'))
                current_date = f'{year + 1911}{month:02}{day:02}'

            if pd.notna(row[1]):
                product_code = row[1]
                product_name = row[2]
                quantity = row[3]

                data.append([current_customer_code, current_customer, current_date, product_code, product_name, quantity])

        result_df = pd.DataFrame(data, columns=['Customer Code', 'Customer Name', 'Date', 'Product Code', 'Product Name', 'Quantity'])

        # Add fixed columns
        result_df.insert(0, 'Column1', 'INV')
        result_df.insert(1, 'Column2', 'U')
        result_df.insert(2, 'Column3', '30010061')
        result_df.insert(3, 'Column4', '向日葵')

        # --- ✅ CUSTOMER MAPPING ---
        dfs_mapping = {
            sheet: pd.read_excel(mapping_file, sheet_name=sheet)
            for sheet in pd.ExcelFile(mapping_file).sheet_names
        }

        df_customer = dfs_mapping["Customer Mapping"]
        df_customer = df_customer[[
            "ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", "ASI_CRM_Mapping_Cust_No__c"
        ]]
        df_customer['Cust_CompositeKey'] = normalize_key(df_customer['ASI_CRM_Offtake_Customer_No__c']) + '|' + normalize_key(df_customer['ASI_CRM_Mapping_Cust_No__c'])
        df_customer = df_customer.drop_duplicates(subset="Cust_CompositeKey")

        result_df['Cust_CompositeKey'] = normalize_key(result_df['Customer Code']) + '|' + '30010061'

        result_df = result_df.merge(
            df_customer[['Cust_CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c']],
            left_on='Cust_CompositeKey',
            right_on='Cust_CompositeKey',
            how="left"
        )

        result_df["Customer Code"] = result_df["ASI_CRM_JDE_Cust_No_Formula__c"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        result_df.drop(columns=['Cust_CompositeKey', "ASI_CRM_JDE_Cust_No_Formula__c"], inplace=True)

        # --- ✅ SKU MAPPING ---
        df_sku = dfs_mapping["SKU Mapping"]
        df_sku = df_sku[[
            "ASI_CRM_Offtake_Product__c", "ASI_CRM_SKU_Code__c", "ASI_CRM_Mapping_Cust_Code__c"
        ]]
        df_sku['Prod_CompositeKey'] = normalize_key(df_sku['ASI_CRM_Offtake_Product__c']) + '|' + normalize_key(df_sku['ASI_CRM_Mapping_Cust_Code__c'])
        df_sku = df_sku.drop_duplicates(subset="Prod_CompositeKey")

        result_df['Prod_CompositeKey'] = normalize_key(result_df['Product Code']) + '|' + '30010061'

        result_df = result_df.merge(
            df_sku[['Prod_CompositeKey', 'ASI_CRM_SKU_Code__c']],
            left_on='Prod_CompositeKey',
            right_on='Prod_CompositeKey',
            how="left"
        )

        product_index = result_df.columns.get_loc("Product Code")
        result_df.insert(product_index, "PRT Product Code", result_df["ASI_CRM_SKU_Code__c"].astype(str).str.strip())
        result_df.drop(columns=['Prod_CompositeKey', "ASI_CRM_SKU_Code__c"], inplace=True)

        # Preview data in Streamlit
        st.write("✅ Processed Data Preview:")
        show_mapping_preview(result_df)

        output_filename = "30010061 transformation.xlsx"
        result_df.to_excel(output_filename, index=False, header=False)

        with open(output_filename, "rb") as f:
            st.download_button(label="📥 Download Processed File", data=f, file_name=output_filename)

elif transformation_choice == "30010010 酒倉盛豐行":
    raw_data_file = st.file_uploader("Upload Raw Sales Data", type=["xlsx"], key="sakakura_raw")
    mapping_file = st.file_uploader("Upload Mapping File", type=["xlsx"], key="sakakura_mapping")

    if raw_data_file and mapping_file:
        raw_df = pd.read_excel(raw_data_file, sheet_name=0, header=None)
        # Extract date from cell A5
        date_string = str(raw_df.iloc[4, 0])
        match = re.search(r'至\s*(\d{3}/\d{2}/\d{2})', date_string)
        if match:
            roc_date = match.group(1)
            year, month, day = map(int, roc_date.split('/'))
            final_date = f"{year + 1911}{month:02d}{day:02d}"
        else:
            final_date = None

        current_product_code = None
        current_product_name = None
        data = []

        for _, row in raw_df.iterrows():
            col_a = str(row[0]).strip() if pd.notna(row[0]) else ""
            col_b = str(row[1]).strip() if pd.notna(row[1]) else ""
            col_d = row[3] if pd.notna(row[3]) else None

            if "貨品編號" in col_a and "貨品名稱" in col_a:
                match = re.search(r'貨品編號[:：]([A-Z0-9\-]+)\s+貨品名稱[:：](.+)', col_a)
                if match:
                    current_product_code = match.group(1).strip()
                    current_product_name = match.group(2).strip()
                continue

            if "小計" in col_a or "小計" in col_b:
                continue

            if col_a and col_b and isinstance(col_d, (int, float)) and current_product_code:
                data.append([
                    col_a, col_b, final_date,
                    current_product_code, current_product_name,
                    int(col_d)
                ])

        df_cleaned = pd.DataFrame(data, columns=[
            "Customer Code", "Customer Name", "Date",
            "Product Code", "Product Name", "Quantity"
        ])

        mapping_customer = pd.read_excel(mapping_file, sheet_name="Customer Mapping")
        mapping_customer = mapping_customer[[
            "ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", "ASI_CRM_Mapping_Cust_No__c"
        ]]
        mapping_customer['Cust_CompositeKey'] = normalize_key(mapping_customer['ASI_CRM_Offtake_Customer_No__c']) + '|' + normalize_key(mapping_customer['ASI_CRM_Mapping_Cust_No__c'])
        mapping_customer = mapping_customer.drop_duplicates(subset="Cust_CompositeKey")

        df_cleaned['Cust_CompositeKey'] = normalize_key(df_cleaned['Customer Code']) + '|' + '30010010'

        df_cleaned = df_cleaned.merge(
            mapping_customer[['Cust_CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c']],
            left_on='Cust_CompositeKey',
            right_on='Cust_CompositeKey',
            how="left"
        )

        df_cleaned["Customer Code"] = df_cleaned["ASI_CRM_JDE_Cust_No_Formula__c"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        df_cleaned.drop(columns=['Cust_CompositeKey', "ASI_CRM_JDE_Cust_No_Formula__c"], inplace=True)

        mapping_sku = pd.read_excel(mapping_file, sheet_name="SKU Mapping")
        mapping_sku = mapping_sku[[
            "ASI_CRM_Offtake_Product__c", "ASI_CRM_SKU_Code__c", "ASI_CRM_Mapping_Cust_Code__c"
        ]]
        mapping_sku['Prod_CompositeKey'] = normalize_key(mapping_sku['ASI_CRM_Offtake_Product__c']) + '|' + normalize_key(mapping_sku['ASI_CRM_Mapping_Cust_Code__c'])
        mapping_sku = mapping_sku.drop_duplicates(subset="Prod_CompositeKey")

        df_cleaned['Prod_CompositeKey'] = normalize_key(df_cleaned['Product Code']) + '|' + '30010010'

        df_cleaned = df_cleaned.merge(
            mapping_sku[['Prod_CompositeKey', 'ASI_CRM_SKU_Code__c']],
            left_on='Prod_CompositeKey',
            right_on='Prod_CompositeKey',
            how="left"
        )

        product_code_index = df_cleaned.columns.get_loc("Product Code")
        df_cleaned.insert(product_code_index, "PRT Product Code", df_cleaned["ASI_CRM_SKU_Code__c"].astype(str).str.strip())
        df_cleaned.drop(columns=['Prod_CompositeKey', "ASI_CRM_SKU_Code__c"], inplace=True)

        df_cleaned.insert(0, "Column1", "INV")
        df_cleaned.insert(1, "Column2", "U")
        df_cleaned.insert(2, "Column3", "30010010")
        df_cleaned.insert(3, "Column4", "酒倉 ON")

        st.write("✅ Processed Data Preview:")
        show_mapping_preview(df_cleaned)

        output_filename = "30010010 transformation.xlsx"
        df_cleaned.to_excel(output_filename, index=False, header=False)

        with open(output_filename, "rb") as f:
            st.download_button(label="📥 Download Processed File", data=f, file_name=output_filename)

elif transformation_choice == "30010013 酒田":
    raw_data_file = st.file_uploader("Upload Raw Sales Data", type=["xlsx", "xls"], key="sakata_raw")
    mapping_file = st.file_uploader("Upload Mapping File", type=["xlsx"], key="sakata_mapping")

    if raw_data_file and mapping_file:
        raw_df = pd.read_excel(raw_data_file, sheet_name=0, header=None)  # Use first sheet

        # Extract ROC date from cell A5
        date_string = str(raw_df.iloc[4, 0])
        match = re.search(r'至\s*(\d{3}/\d{2}/\d{2})', date_string)
        if match:
            roc_date = match.group(1)
            year, month, day = map(int, roc_date.split('/'))
            final_date = f"{year + 1911}{month:02d}{day:02d}"
        else:
            final_date = None

        current_product_code = None
        current_product_name = None
        data = []

        for _, row in raw_df.iterrows():
            col_a = str(row[0]).strip() if pd.notna(row[0]) else ""
            col_b = str(row[1]).strip() if pd.notna(row[1]) else ""
            col_f = row.iloc[5] if len(row) > 5 and pd.notna(row.iloc[5]) else None  # SAFE

            if "貨品編號" in col_a and "貨品名稱" in col_a:
                match = re.search(r'貨品編號[:：]([A-Z0-9\-]+)\s+貨品名稱[:：](.+)', col_a)
                if match:
                    current_product_code = match.group(1).strip()
                    current_product_name = match.group(2).strip()
                continue

            if "小計" in col_a or "小計" in col_b:
                continue

            if re.match(r'^[A-Z]', col_a):  # Allow any valid Latin-starting code
                if col_f and isinstance(col_f, (int, float)):
                    data.append([
                        col_a, col_b, final_date,
                        current_product_code, current_product_name,
                        int(col_f)
                    ])

        df_cleaned = pd.DataFrame(data, columns=[
            "Customer Code", "Customer Name", "Date",
            "Product Code", "Product Name", "Quantity"
        ])

        # Load customer mapping
        mapping_customer = pd.read_excel(mapping_file, sheet_name="Customer Mapping")
        mapping_customer = mapping_customer[[
            "ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", "ASI_CRM_Mapping_Cust_No__c"
        ]]
        mapping_customer['Cust_CompositeKey'] = normalize_key(mapping_customer['ASI_CRM_Offtake_Customer_No__c']) + '|' + normalize_key(mapping_customer['ASI_CRM_Mapping_Cust_No__c'])
        mapping_customer = mapping_customer.drop_duplicates(subset="Cust_CompositeKey")

        df_cleaned['Cust_CompositeKey'] = normalize_key(df_cleaned['Customer Code']) + '|' + '30010013'

        df_cleaned = df_cleaned.merge(
            mapping_customer[['Cust_CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c']],
            left_on='Cust_CompositeKey',
            right_on='Cust_CompositeKey',
            how="left"
        )

        df_cleaned["Customer Code"] = df_cleaned["ASI_CRM_JDE_Cust_No_Formula__c"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        df_cleaned.drop(columns=['Cust_CompositeKey', "ASI_CRM_JDE_Cust_No_Formula__c"], inplace=True)

        # Load SKU mapping
        mapping_sku = pd.read_excel(mapping_file, sheet_name="SKU Mapping")
        mapping_sku = mapping_sku[[
            "ASI_CRM_Offtake_Product__c", "ASI_CRM_SKU_Code__c", "ASI_CRM_Mapping_Cust_Code__c"
        ]]
        mapping_sku['Prod_CompositeKey'] = normalize_key(mapping_sku['ASI_CRM_Offtake_Product__c']) + '|' + normalize_key(mapping_sku['ASI_CRM_Mapping_Cust_Code__c'])
        mapping_sku = mapping_sku.drop_duplicates(subset="Prod_CompositeKey")

        df_cleaned['Prod_CompositeKey'] = normalize_key(df_cleaned['Product Code']) + '|' + '30010013'

        df_cleaned = df_cleaned.merge(
            mapping_sku[['Prod_CompositeKey', 'ASI_CRM_SKU_Code__c']],
            left_on='Prod_CompositeKey',
            right_on='Prod_CompositeKey',
            how="left"
        )

        product_code_index = df_cleaned.columns.get_loc("Product Code")
        df_cleaned.insert(product_code_index, "PRT Product Code", df_cleaned["ASI_CRM_SKU_Code__c"].astype(str).str.strip())
        df_cleaned.drop(columns=['Prod_CompositeKey', "ASI_CRM_SKU_Code__c"], inplace=True)

        # Insert fixed identifier columns
        df_cleaned.insert(0, "Column1", "INV")
        df_cleaned.insert(1, "Column2", "U")
        df_cleaned.insert(2, "Column3", "30010013")
        df_cleaned.insert(3, "Column4", "酒田 ON")

        st.write("✅ Processed Data Preview:")
        show_mapping_preview(df_cleaned)

        output_filename = "30010013 transformation.xlsx"
        df_cleaned.to_excel(output_filename, index=False, header=False)

        with open(output_filename, "rb") as f:
            st.download_button(label="📥 Download Processed File", data=f, file_name=output_filename)

elif transformation_choice == "30010059 誠邦有限公司":
    raw_data_file = st.file_uploader("Upload Raw Sales Data", type=["xlsx"], key="raw_30010059")
    mapping_file = st.file_uploader("Upload Mapping File", type=["xlsx"], key="mapping_30010059")

    if raw_data_file is not None and mapping_file is not None:
        import re
        import pandas as pd

        # --- helper: remove trailing .0 and invisible spaces ---
        # 20260413 Wayne Wang: Fix 30010059 clean_code pyarrow regex issue by forcing Python string backend
        def clean_code(series: pd.Series) -> pd.Series:
            s = pd.Series(series, copy=False).astype("string[python]").fillna("")
            return (
                s.str.replace("\u00A0", "", regex=False)
                 .str.replace("\u2007", "", regex=False)
                 .str.replace("\u202F", "", regex=False)
                 .str.replace("\u3000", "", regex=False)
                 .str.strip()
                 .str.replace(r"\.0+$", "", regex=True)
            )

        # ---------- read raw ----------
        raw_df = pd.read_excel(raw_data_file, sheet_name=0, header=None)

        # Step 1: detect format A/B
        offset = 0
        for i in range(10, len(raw_df)):
            row = raw_df.iloc[i]
            col_a = str(row[0]).strip() if pd.notna(row[0]) else ""
            col_b = str(row[1]).strip() if pd.notna(row[1]) else ""
            if re.match(r"\d{4}/\d{2}/\d{2}|\d{3}/\d{2}/\d{2}", col_a):
                offset = 0 if col_b.startswith("\u92b7") else 1  # 銷
                break

        # Step 2: extract transactions
        data = []
        current_product_code = None
        current_product_name = None
        found_first_product = False

        for i in range(len(raw_df)):
            row = raw_df.iloc[i]
            col_a = str(row[0]).strip() if pd.notna(row[0]) else ""
            col_b = str(row[1 - offset]).strip() if pd.notna(row[1 - offset]) else ""
            col_c = str(row[2 - offset]).strip() if pd.notna(row[2 - offset]) else ""
            col_d = str(row[3 - offset]).strip() if pd.notna(row[3 - offset]) else ""
            col_e = row[4 - offset] if pd.notna(row[4 - offset]) else None

            col_a_clean = col_a.replace('\u3000', ' ').replace('\xa0', ' ').strip()

            # Match both 【】 and []
            if "貨品編號:" in col_a_clean:
                m = re.search(r"貨品編號:\s*[\[\【]([^\]\】]+)[\]\】]\s*(.+)", col_a_clean)
                if m:
                    current_product_code = m.group(1).strip()
                    current_product_name = m.group(2).strip()
                    found_first_product = True
                continue

            if not found_first_product:
                continue

            if ("合計" in col_a_clean) or ("小計" in col_a_clean):
                continue

            if col_c and isinstance(col_e, (int, float)) and current_product_code and current_product_name:
                try:
                    y, mth, d = map(int, col_a_clean.split("/"))
                    if y < 1911:
                        y += 1911
                    gregorian_date = f"{y}{mth:02d}{d:02d}"
                except Exception:
                    gregorian_date = col_a_clean

                data.append([
                    col_c, col_d, gregorian_date,
                    current_product_code, current_product_name,
                    int(col_e)
                ])

        df_cleaned = pd.DataFrame(data, columns=[
            "Customer Code", "Customer Name", "Date",
            "Product Code", "Product Name", "Quantity"
        ])

        # ---------- load mappings ----------
        xlsx = pd.ExcelFile(mapping_file)
        dfs_mapping = {sheet: pd.read_excel(mapping_file, sheet_name=sheet, dtype=str) for sheet in xlsx.sheet_names}

        # ✅ Customer mapping using Composite Key (Customer + Customer_No) - filter for 30010059 only
        df_customer_all = dfs_mapping["Customer Mapping"]
        df_customer = df_customer_all[df_customer_all["ASI_CRM_Mapping_Cust_No__c"].astype(str).str.replace(r"\.0$", "", regex=True) == "30010059"].copy()
        
        df_customer['Cust_CompositeKey'] = (
            normalize_key(df_customer['ASI_CRM_Offtake_Customer_No__c']) + '|' + normalize_key(df_customer['ASI_CRM_Mapping_Cust_No__c'])
        )
        df_customer = df_customer.drop_duplicates(subset='Cust_CompositeKey')
        
        df_cleaned['Cust_CompositeKey'] = (
            normalize_key(df_cleaned['Customer Code']) + '|' + '30010059'
        )

        df_cleaned = df_cleaned.merge(
            df_customer[['Cust_CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c']],
            on='Cust_CompositeKey',
            how='left'
        )

        df_cleaned["Customer Code"] = clean_code(df_cleaned["ASI_CRM_JDE_Cust_No_Formula__c"])
        df_cleaned.drop(
            columns=['Cust_CompositeKey', "ASI_CRM_JDE_Cust_No_Formula__c"],
            inplace=True
        )

        # ✅ SKU mapping using Composite Key (Product + Customer_Code) - filter for 30010059 only
        df_sku_mapping_all = dfs_mapping["SKU Mapping"]
        df_sku_mapping = df_sku_mapping_all[df_sku_mapping_all["ASI_CRM_Mapping_Cust_Code__c"].astype(str).str.replace(r"\.0$", "", regex=True) == "30010059"].copy()
        
        df_sku_mapping['Prod_CompositeKey'] = (
            normalize_key(df_sku_mapping['ASI_CRM_Offtake_Product__c']) + '|' + normalize_key(df_sku_mapping['ASI_CRM_Mapping_Cust_Code__c'])
        )
        df_sku_mapping = df_sku_mapping.drop_duplicates(subset='Prod_CompositeKey')
        
        df_cleaned['Prod_CompositeKey'] = (
            normalize_key(df_cleaned['Product Code']) + '|' + '30010059'
        )

        df_cleaned = df_cleaned.merge(
            df_sku_mapping[['Prod_CompositeKey', 'ASI_CRM_SKU_Code__c']],
            on='Prod_CompositeKey',
            how='left'
        )

        product_index = df_cleaned.columns.get_loc("Product Code")
        df_cleaned.insert(
            product_index,
            "PRT Product Code",
            clean_code(df_cleaned["ASI_CRM_SKU_Code__c"])
        )
        df_cleaned.drop(columns=['Prod_CompositeKey', "ASI_CRM_SKU_Code__c"], inplace=True)

        # ---------- fixed columns + final ----------
        fixed_df = pd.DataFrame({
            "Column1": ["INV"] * len(df_cleaned),
            "Column2": ["U"] * len(df_cleaned),
            "Column3": ["30010059"] * len(df_cleaned),
            "Column4": ["誠邦有限公司"] * len(df_cleaned)
        })

        df_final = pd.concat([fixed_df, df_cleaned], axis=1)

        # Final safety: ensure Customer Code is text and clean
        df_final["Customer Code"] = clean_code(df_final["Customer Code"]).astype("string")

        st.write("✅ Processed Data Preview:")
        show_mapping_preview(df_final)

        output_filename = "processed_30010059.xlsx"
        df_final.to_excel(output_filename, index=False, header=False)

        with open(output_filename, "rb") as f:
            st.download_button(label="📅 Download Processed File", data=f, file_name=output_filename)


elif transformation_choice == "30010315 圳程":
    raw_data_file = st.file_uploader("Upload Raw Sales Data", type=["xlsx"], key="zc_raw")
    mapping_file = st.file_uploader("Upload Mapping File", type=["xlsx"], key="zc_mapping")

    if raw_data_file and mapping_file:
        import openpyxl

        wb = openpyxl.load_workbook(raw_data_file, data_only=True)
        ws = wb.active

        # Try B3, then B4 if B3 is empty
        report_date_raw = ""
        for cell in ["B3", "B4"]:
            val = ws[cell].value
            if val:
                report_date_raw = str(val).strip()
                break

        # Parse the date string if available
        report_date = ""
        if "~" in report_date_raw:
            right_date = report_date_raw.split("~")[-1].strip()
            if len(right_date.split("/")) == 3:
                y, m, d = right_date.split("/")
                report_date = f"{int(y):04}{int(m):02}{int(d):02}"



        records = []
        product_name = product_code = customer_name = customer_code = None

        for i in range(ws.max_row):
            b = str(ws.cell(row=i+1, column=2).value).strip() if ws.cell(row=i+1, column=2).value else ""
            c = str(ws.cell(row=i+1, column=3).value).strip() if ws.cell(row=i+1, column=3).value else ""
            e = ws.cell(row=i+1, column=5).value if ws.cell(row=i+1, column=5).value else None

            if "(" in b and ")" in b:
                last_open = b.rfind("(")
                last_close = b.rfind(")")
                code = b[last_open + 1 : last_close]
                name = b[:last_open].strip()

                if i+2 < ws.max_row and str(ws.cell(row=i+2, column=2).value).strip() == "單據類別":
                    customer_name = name
                    customer_code = code
                else:
                    product_name = name
                    product_code = code

            if b == "出貨單" and c and isinstance(e, (int, float)):
                records.append({
                    "Customer Code": customer_code,
                    "Customer Name": customer_name,
                    "Date": report_date,
                    "Product Code": product_code,
                    "Product Name": product_name,
                    "Quantity": int(e),
                    "Document Number": c
                })

        df_transformed = pd.DataFrame(records)
        df_transformed.insert(0, "Column1", "INV")
        df_transformed.insert(1, "Column2", "U")
        df_transformed.insert(2, "Column3", "30010315")
        df_transformed.insert(3, "Column4", "圳程有限公司")

        # Load mappings
        dfs_mapping = {
            sheet: pd.read_excel(mapping_file, sheet_name=sheet)
            for sheet in pd.ExcelFile(mapping_file).sheet_names
        }

        # Customer mapping using Composite Key
        df_customer = dfs_mapping["Customer Mapping"]
        df_customer = df_customer[[
            "ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", "ASI_CRM_Mapping_Cust_No__c"
        ]]
        df_customer['CompositeKey'] = normalize_key(df_customer['ASI_CRM_Offtake_Customer_No__c']) + '|' + normalize_key(df_customer['ASI_CRM_Mapping_Cust_No__c'])
        df_customer = df_customer.drop_duplicates(subset=['CompositeKey'])

        df_transformed['Cust_CompositeKey'] = normalize_key(df_transformed['Customer Code']) + '|' + '30010315'

        df_transformed = df_transformed.merge(
            df_customer[['CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c']],
            left_on='Cust_CompositeKey',
            right_on='CompositeKey',
            how='left'
        )

        df_transformed["Customer Code"] = df_transformed["ASI_CRM_JDE_Cust_No_Formula__c"].astype(str).str.replace(r"\.0$", "", regex=True)
        df_transformed.drop(columns=['Cust_CompositeKey', 'CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c'], inplace=True)

        # SKU mapping using Composite Key
        df_sku = dfs_mapping["SKU Mapping"]
        df_sku = df_sku[[
            "ASI_CRM_Offtake_Product__c", "ASI_CRM_SKU_Code__c", "ASI_CRM_Mapping_Cust_Code__c"
        ]]
        df_sku['CompositeKey'] = normalize_key(df_sku['ASI_CRM_Offtake_Product__c']) + '|' + normalize_key(df_sku['ASI_CRM_Mapping_Cust_Code__c'])
        df_sku = df_sku.drop_duplicates(subset=['CompositeKey'])

        df_transformed['Prod_CompositeKey'] = normalize_key(df_transformed['Product Code']) + '|' + '30010315'

        df_transformed = df_transformed.merge(
            df_sku[['CompositeKey', 'ASI_CRM_SKU_Code__c']],
            left_on='Prod_CompositeKey',
            right_on='CompositeKey',
            how='left'
        )

        product_index = df_transformed.columns.get_loc("Product Code")
        df_transformed.insert(product_index, "PRT Product Code", df_transformed["ASI_CRM_SKU_Code__c"].astype(str).str.strip())
        df_transformed.drop(columns=['Prod_CompositeKey', 'CompositeKey', 'ASI_CRM_SKU_Code__c'], inplace=True)

        # Reorder for consistency
        column_order = ["Column1", "Column2", "Column3", "Column4", "Customer Code", "Customer Name", "Date", "PRT Product Code", "Product Code", "Product Name", "Quantity", "Document Number"]
        df_transformed = df_transformed[column_order]

        st.write("✅ Processed Data Preview:")
        show_mapping_preview(df_transformed)

        output_filename = "30010315_transformation.xlsx"
        df_transformed.to_excel(output_filename, index=False, header=False)

        with open(output_filename, "rb") as f:
            st.download_button(label="📥 Download Processed File", data=f, file_name=output_filename)
            
elif transformation_choice == "30030088 九久":
    raw_data_file = st.file_uploader("Upload Raw Sales Data", type=["xlsx"], key="jj_raw")
    mapping_file = st.file_uploader("Upload Mapping File", type=["xlsx"], key="jj_mapping")

    if raw_data_file and mapping_file:
        import openpyxl

        df_raw = pd.read_excel(raw_data_file, sheet_name=0, header=None)
        extracted_data = []

        i = 0
        while i < len(df_raw):
            row = df_raw.iloc[i, 0]

            if isinstance(row, str) and row.startswith("貨品編號:"):
                product_code = row.replace("貨品編號:", "").split()[0].strip()
                product_name = row.replace("貨品編號:", "").split(maxsplit=1)[1].strip() if len(row.split()) > 1 else ""

                data_start = i + 5
                while data_start < len(df_raw):
                    entry = df_raw.iloc[data_start]

                    if isinstance(entry[0], str) and entry[0].startswith("貨品編號:"):
                        break

                    # ✅ Skip if inbound: check if column E is '進貨單'
                    if str(entry[4]).strip() == "進貨單":
                        data_start += 1
                        continue

                    # Check if entry is valid (i.e., not empty)
                    if pd.isna(entry[0]) or pd.isna(entry[1]) or pd.isna(entry[2]):
                        data_start += 1
                        continue

                    # Initialize return flag
                    is_return = False

                    # ✅ Skip if inbound: check if column E is '進貨單'
                    # ✅ If it's a return '銷退單', we mark it and negate quantity later
                    doc_type = str(entry[4]).strip()
                    if doc_type == "進貨單":
                        data_start += 1
                        continue
                    elif doc_type == "銷退單":
                        is_return = True

                    try:
                        report_date = entry[0]
                        document_number = entry[1]
                        customer_code = entry[2]
                        customer_name = entry[3]
                        quantity = entry[6]

                        if pd.notna(quantity) and isinstance(quantity, (int, float)):
                            if is_return:
                                quantity = -abs(int(quantity))  # Ensure it's negative
                            extracted_data.append({
                                "Customer Code": str(customer_code).strip().split(".")[0],
                                "Customer Name": str(customer_name).strip(),
                                "Date": report_date,
                                "Product Code": product_code,
                                "Product Name": product_name,
                                "Quantity": int(quantity),
                                "Document Number": document_number
                            })
                    except Exception:
                        pass
                    data_start += 1
            i += 1


        df_transformed = pd.DataFrame(extracted_data)

        # Convert Minguo date to Gregorian YYYYMMDD
        def convert_minguo_date(minguo_str):
            try:
                parts = str(minguo_str).split('/')
                if len(parts) != 3:
                    return None
                year = int(parts[0]) + 1911
                month = int(parts[1])
                day = int(parts[2])
                return f"{year:04d}{month:02d}{day:02d}"
            except Exception:
                return None

        df_transformed["Date"] = df_transformed["Date"].apply(convert_minguo_date)

        # Add fixed columns
        df_transformed.insert(0, "Column4", "九久")
        df_transformed.insert(0, "Column3", "30030088")
        df_transformed.insert(0, "Column2", "U")
        df_transformed.insert(0, "Column1", "INV")

        # Load mapping sheets
        dfs_mapping = {
            sheet: pd.read_excel(mapping_file, sheet_name=sheet, dtype=str)
            for sheet in pd.ExcelFile(mapping_file).sheet_names
        }

        # ✅ Customer mapping using Composite Key (Customer + Customer_No) - filter for 30030088 only
        df_customer_all = dfs_mapping["Customer Mapping"]
        df_customer = df_customer_all[df_customer_all["ASI_CRM_Mapping_Cust_No__c"].astype(str).str.replace(r"\.0$", "", regex=True) == "30030088"].copy()
        
        df_customer['Cust_CompositeKey'] = (
            normalize_key(df_customer['ASI_CRM_Offtake_Customer_No__c']) + '|' + normalize_key(df_customer['ASI_CRM_Mapping_Cust_No__c'])
        )
        df_customer = df_customer.drop_duplicates(subset='Cust_CompositeKey')
        
        df_transformed['Cust_CompositeKey'] = (
            normalize_key(df_transformed['Customer Code']) + '|' + '30030088'
        )

        df_transformed = df_transformed.merge(
            df_customer[['Cust_CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c']],
            on='Cust_CompositeKey',
            how='left'
        )

        df_transformed["Customer Code"] = df_transformed["ASI_CRM_JDE_Cust_No_Formula__c"].astype(str).str.replace(r"\.0$", "", regex=True)
        df_transformed.drop(
            columns=['Cust_CompositeKey', "ASI_CRM_JDE_Cust_No_Formula__c"],
            inplace=True
        )

        # ✅ SKU mapping using Composite Key (Product + Customer_Code) - filter for 30030088 only
        df_sku_all = dfs_mapping["SKU Mapping"]
        df_sku = df_sku_all[df_sku_all["ASI_CRM_Mapping_Cust_Code__c"].astype(str).str.replace(r"\.0$", "", regex=True) == "30030088"].copy()
        
        df_sku['Prod_CompositeKey'] = (
            normalize_key(df_sku['ASI_CRM_Offtake_Product__c']) + '|' + normalize_key(df_sku['ASI_CRM_Mapping_Cust_Code__c'])
        )
        df_sku = df_sku.drop_duplicates(subset='Prod_CompositeKey')
        
        df_transformed['Prod_CompositeKey'] = (
            normalize_key(df_transformed['Product Code']) + '|' + '30030088'
        )

        df_transformed = df_transformed.merge(
            df_sku[['Prod_CompositeKey', 'ASI_CRM_SKU_Code__c']],
            on='Prod_CompositeKey',
            how='left'
        )

        product_index = df_transformed.columns.get_loc("Product Code")
        df_transformed.insert(product_index, "PRT Product Code", df_transformed["ASI_CRM_SKU_Code__c"].astype(str).str.strip())
        df_transformed.drop(columns=['Prod_CompositeKey', "ASI_CRM_SKU_Code__c"], inplace=True)

        # Final column order
        column_order = ["Column1", "Column2", "Column3", "Column4", "Customer Code", "Customer Name", "Date", "PRT Product Code", "Product Code", "Product Name", "Quantity", "Document Number"]
        df_transformed = df_transformed[column_order]

        st.write("✅ Processed Data Preview:")
        show_mapping_preview(df_transformed)

        output_filename = "30030088_transformation.xlsx"
        df_transformed.to_excel(output_filename, index=False, header=False)

        with open(output_filename, "rb") as f:
            st.download_button(label="📥 Download Processed File", data=f, file_name=output_filename)


elif transformation_choice == "30020145 鏵錡":
    raw_data_file = st.file_uploader("Upload Raw Sales Data", type=["xlsx"], key="30020145_raw")
    mapping_file = st.file_uploader("Upload Mapping File", type=["xlsx"], key="30020145_mapping")

    if raw_data_file and mapping_file:
        import pandas as pd
        import re

        def extract_product_data_from_workbook(file):
            xls = pd.ExcelFile(file)
            combined_data = []

            for sheet_name in xls.sheet_names:
                df = pd.read_excel(file, sheet_name=sheet_name, header=None)

                merged_cell_value = str(df.iloc[2, 0])
                product_match = re.search(r"貨品編號[:：]([A-Z0-9\-]+)\s+(.*)", merged_cell_value)

                if not product_match:
                    continue

                product_code = product_match.group(1).strip()
                product_name = product_match.group(2).strip()

                df_data = df.iloc[8:, :8].copy()
                df_data.columns = ["Date", "Document No", "Customer Code", "Distributor", "Customer Name", "Quantity", "Unit", "Note"]

                for _, row in df_data.iterrows():
                    if pd.isna(row["Date"]) or pd.isna(row["Customer Code"]) or pd.isna(row["Quantity"]):
                        continue

                    combined_data.append({
                        "Customer Code": row["Customer Code"],
                        "Customer Name": row["Customer Name"],
                        "Date": row["Date"],
                        "Product Code": product_code,
                        "Product Name": product_name,
                        "Quantity": row["Quantity"],
                        "Document No": row["Document No"]
                    })

            return pd.DataFrame(combined_data)

        def convert_minguo_to_gregorian(date_str):
            try:
                parts = str(date_str).split("/")
                if len(parts) != 3:
                    return None
                year = int(parts[0]) + 1911
                month = int(parts[1])
                day = int(parts[2])
                return f"{year:04d}{month:02d}{day:02d}"
            except:
                return None

        df_combined = extract_product_data_from_workbook(raw_data_file)
        df_combined["Date"] = df_combined["Date"].apply(convert_minguo_to_gregorian)

        # Load mapping sheets
        dfs_mapping = {
            sheet: pd.read_excel(mapping_file, sheet_name=sheet)
            for sheet in pd.ExcelFile(mapping_file).sheet_names
        }

        # Customer Mapping using Composite Key
        df_customer = dfs_mapping["Customer Mapping"]
        df_customer = df_customer[[
            "ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", "ASI_CRM_Mapping_Cust_No__c"
        ]]
        df_customer['CompositeKey'] = normalize_key(df_customer['ASI_CRM_Offtake_Customer_No__c']) + '|' + normalize_key(df_customer['ASI_CRM_Mapping_Cust_No__c'])
        df_customer = df_customer.drop_duplicates(subset=['CompositeKey'])

        df_combined['Cust_CompositeKey'] = normalize_key(df_combined['Customer Code']) + '|' + '30020145'

        df_combined = df_combined.merge(
            df_customer[['CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c']],
            left_on='Cust_CompositeKey',
            right_on='CompositeKey',
            how='left'
        )

        df_combined["Customer Code"] = df_combined["ASI_CRM_JDE_Cust_No_Formula__c"].astype(str).str.replace(r"\.0$", "", regex=True)
        df_combined.drop(columns=['Cust_CompositeKey', 'CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c'], inplace=True)

        # SKU Mapping using Composite Key
        df_sku = dfs_mapping["SKU Mapping"]
        df_sku = df_sku[[
            "ASI_CRM_Offtake_Product__c", "ASI_CRM_SKU_Code__c", "ASI_CRM_Mapping_Cust_Code__c"
        ]]
        df_sku['CompositeKey'] = normalize_key(df_sku['ASI_CRM_Offtake_Product__c']) + '|' + normalize_key(df_sku['ASI_CRM_Mapping_Cust_Code__c'])
        df_sku = df_sku.drop_duplicates(subset=['CompositeKey'])

        df_combined['Prod_CompositeKey'] = normalize_key(df_combined['Product Code']) + '|' + '30020145'

        df_combined = df_combined.merge(
            df_sku[['CompositeKey', 'ASI_CRM_SKU_Code__c']],
            left_on='Prod_CompositeKey',
            right_on='CompositeKey',
            how='left'
        )

        product_index = df_combined.columns.get_loc("Product Code")
        df_combined.insert(product_index, "PRT Product Code", df_combined["ASI_CRM_SKU_Code__c"].astype(str).str.strip())
        df_combined.drop(columns=['Prod_CompositeKey', 'CompositeKey', 'ASI_CRM_SKU_Code__c'], inplace=True)

        # Insert fixed columns
        df_combined.insert(0, "Column4", "任我行")
        df_combined.insert(0, "Column3", "30020145")
        df_combined.insert(0, "Column2", "U")
        df_combined.insert(0, "Column1", "INV")

        # Preview result
        st.write("✅ Processed Data Preview:")
        show_mapping_preview(df_combined)

        output_filename = "30020145_transformation.xlsx"
        df_combined.to_excel(output_filename, index=False, header=False)

        with open(output_filename, "rb") as f:
            st.download_button(label="📥 Download Processed File", data=f, file_name=output_filename)

elif transformation_choice == "30010199 振泰 OFF":
    import pandas as pd
    import streamlit as st

    raw_data_file = st.file_uploader("Upload Raw Sales Data", type=["xls"], key="zhen_tai_raw")
    mapping_file = st.file_uploader("Upload Mapping File", type=["xlsx"], key="zhen_tai_mapping")

    if raw_data_file is not None and mapping_file is not None:
        def extract_from_date_sheets(file):
            xls = pd.ExcelFile(file)
            all_data = []
            sheet_dates = {}

            for sheet_name in xls.sheet_names:
                df = pd.read_excel(file, sheet_name=sheet_name, header=None)
                product_code = None
                product_name = None

                # ✅ Skip sheet if A5 is missing
                if df.shape[0] <= 4 or pd.isna(df.iloc[4, 0]):
                    continue

                # Extract date from A5
                raw_date_cell = str(df.iloc[4, 0])

                if "至" in raw_date_cell:
                    raw_date = raw_date_cell.split("至")[1].strip()
                    try:
                        parts = raw_date.split("/")
                        year = int(parts[0]) + 1911
                        month = int(parts[1])
                        day = int(parts[2])
                        formatted_date = f"{year:04d}{month:02d}{day:02d}"
                    except:
                        formatted_date = None
                else:
                    formatted_date = None
                sheet_dates[sheet_name] = formatted_date

                for i in range(len(df)):
                    cell_value = str(df.iloc[i, 0]).strip()
                    if cell_value.startswith("貨品編號:"):
                        rest = cell_value.replace("貨品編號:", "", 1).strip()
                        parts = rest.split("貨品名稱:")
                        product_code = parts[0].strip()
                        product_name = parts[1].strip() if len(parts) > 1 else ""
                        continue
                    if "小計" in cell_value or product_code is None:
                        continue

                    customer_code = str(df.iloc[i, 0]).strip()
                    customer_name = str(df.iloc[i, 1]).strip() if pd.notna(df.iloc[i, 1]) else ""
                    quantity = df.iloc[i, 2] if pd.notna(df.iloc[i, 2]) else None

                    if customer_code and quantity and isinstance(quantity, (int, float)):
                        all_data.append({
                            "Sheet": sheet_name,
                            "Customer Code": customer_code,
                            "Customer Name": customer_name,
                            "Date": formatted_date,
                            "Product Code": product_code,
                            "Product Name": product_name,
                            "Quantity": quantity
                        })

            return pd.DataFrame(all_data)

        df = extract_from_date_sheets(raw_data_file)

        # Mapping setup
        dfs_mapping = {
            sheet: pd.read_excel(mapping_file, sheet_name=sheet)
            for sheet in pd.ExcelFile(mapping_file).sheet_names
        }

        # Filter customer mapping
        df_customer_mapping = dfs_mapping["Customer Mapping"]
        df_customer_mapping = df_customer_mapping[
            normalize_key(df_customer_mapping["ASI_CRM_Mapping_Cust_No__c"]) == "30010199"
        ][["ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", "ASI_CRM_Mapping_Cust_No__c"]]
        df_customer_mapping['Cust_CompositeKey'] = normalize_key(df_customer_mapping['ASI_CRM_Offtake_Customer_No__c']) + '|' + normalize_key(df_customer_mapping['ASI_CRM_Mapping_Cust_No__c'])
        df_customer_mapping = df_customer_mapping.drop_duplicates(subset="Cust_CompositeKey")

        df['Cust_CompositeKey'] = normalize_key(df['Customer Code']) + '|' + '30010199'

        df = df.merge(
            df_customer_mapping[['Cust_CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c']],
            left_on='Cust_CompositeKey',
            right_on='Cust_CompositeKey',
            how="left"
        )

        df["Customer Code"] = df["ASI_CRM_JDE_Cust_No_Formula__c"].astype(str).str.replace(r"\.0$", "", regex=True)
        df.drop(columns=['Cust_CompositeKey', "ASI_CRM_JDE_Cust_No_Formula__c"], inplace=True)

        df_sku_mapping = dfs_mapping["SKU Mapping"]
        df_sku_mapping = df_sku_mapping[[
            "ASI_CRM_Offtake_Product__c", "ASI_CRM_SKU_Code__c", "ASI_CRM_Mapping_Cust_Code__c"
        ]]
        df_sku_mapping['Prod_CompositeKey'] = normalize_key(df_sku_mapping['ASI_CRM_Offtake_Product__c']) + '|' + normalize_key(df_sku_mapping['ASI_CRM_Mapping_Cust_Code__c'])
        df_sku_mapping = df_sku_mapping.drop_duplicates(subset="Prod_CompositeKey")

        df['Prod_CompositeKey'] = normalize_key(df['Product Code']) + '|' + '30010199'

        df = df.merge(
            df_sku_mapping[['Prod_CompositeKey', 'ASI_CRM_SKU_Code__c']],
            left_on='Prod_CompositeKey',
            right_on='Prod_CompositeKey',
            how="left"
        )
        df.insert(df.columns.get_loc("Product Code"), "PRT Product Code", df["ASI_CRM_SKU_Code__c"].astype(str).str.strip())
        df.drop(columns=['Prod_CompositeKey', "ASI_CRM_SKU_Code__c"], inplace=True)

        # Add 4 fixed columns
        df.insert(1, "Col1", "INV")
        df.insert(2, "Col2", "U")
        df.insert(3, "Col3", "30010199")
        df.insert(4, "Col4", "振泰 OFF")

        # Optional: Toggle by Month (📅 grouped by available months)
        available_months = sorted(set([d[:6] for d in df["Date"].dropna().astype(str)]))
        month_filter = st.radio("📅 Filter by Month:", ["All"] + available_months)

        if month_filter != "All":
            df = df[df["Date"].astype(str).str.startswith(month_filter)]

        # Final column order (excluding 'Sheet')
        df = df[[
            "Col1", "Col2", "Col3", "Col4",
            "Customer Code", "Customer Name", "Date",
            "PRT Product Code", "Product Code", "Product Name", "Quantity"
        ]]

        st.write("✅ Processed Data Preview:")
        show_mapping_preview(df)

        # Export to Excel (remove first row, no headers)
        output_filename = "30010199_transformation.xlsx"
        df_export = df.copy()
        df_export.to_excel(output_filename, index=False, header=False)

        with open(output_filename, "rb") as f:
            st.download_button(
                label="📥 Download Processed File",
                data=f,
                file_name=output_filename
            )

elif transformation_choice == "30010176 振泰 ON":
    import pandas as pd
    import streamlit as st

    raw_data_file = st.file_uploader("Upload Raw Sales Data", type=["xls"], key="zhen_tai_raw")
    mapping_file = st.file_uploader("Upload Mapping File", type=["xlsx"], key="zhen_tai_mapping")

    if raw_data_file is not None and mapping_file is not None:
        def extract_from_date_sheets(file):
            xls = pd.ExcelFile(file)
            all_data = []
            sheet_dates = {}

            for sheet_name in xls.sheet_names:
                df = pd.read_excel(file, sheet_name=sheet_name, header=None)
                product_code = None
                product_name = None

                # ✅ Skip sheet if A5 is missing
                if df.shape[0] <= 4 or pd.isna(df.iloc[4, 0]):
                    continue

                # Extract date from A5
                raw_date_cell = str(df.iloc[4, 0])

                if "至" in raw_date_cell:
                    raw_date = raw_date_cell.split("至")[1].strip()
                    try:
                        parts = raw_date.split("/")
                        year = int(parts[0]) + 1911
                        month = int(parts[1])
                        day = int(parts[2])
                        formatted_date = f"{year:04d}{month:02d}{day:02d}"
                    except:
                        formatted_date = None
                else:
                    formatted_date = None
                sheet_dates[sheet_name] = formatted_date

                for i in range(len(df)):
                    cell_value = str(df.iloc[i, 0]).strip()
                    if cell_value.startswith("貨品編號:"):
                        rest = cell_value.replace("貨品編號:", "", 1).strip()
                        parts = rest.split("貨品名稱:")
                        product_code = parts[0].strip()
                        product_name = parts[1].strip() if len(parts) > 1 else ""
                        continue
                    if "小計" in cell_value or product_code is None:
                        continue

                    customer_code = str(df.iloc[i, 0]).strip()
                    customer_name = str(df.iloc[i, 1]).strip() if pd.notna(df.iloc[i, 1]) else ""
                    quantity = df.iloc[i, 2] if pd.notna(df.iloc[i, 2]) else None

                    if customer_code and quantity and isinstance(quantity, (int, float)):
                        all_data.append({
                            "Sheet": sheet_name,
                            "Customer Code": customer_code,
                            "Customer Name": customer_name,
                            "Date": formatted_date,
                            "Product Code": product_code,
                            "Product Name": product_name,
                            "Quantity": quantity
                        })

            return pd.DataFrame(all_data)

        df = extract_from_date_sheets(raw_data_file)

        # Mapping setup
        dfs_mapping = {
            sheet: pd.read_excel(mapping_file, sheet_name=sheet)
            for sheet in pd.ExcelFile(mapping_file).sheet_names
        }

        # Filter customer mapping
        df_customer_mapping = dfs_mapping["Customer Mapping"]
        df_customer_mapping = df_customer_mapping[
            normalize_key(df_customer_mapping["ASI_CRM_Mapping_Cust_No__c"]) == "30010176"
        ][["ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", "ASI_CRM_Mapping_Cust_No__c"]]
        df_customer_mapping['Cust_CompositeKey'] = normalize_key(df_customer_mapping['ASI_CRM_Offtake_Customer_No__c']) + '|' + normalize_key(df_customer_mapping['ASI_CRM_Mapping_Cust_No__c'])
        df_customer_mapping = df_customer_mapping.drop_duplicates(subset="Cust_CompositeKey")

        df['Cust_CompositeKey'] = normalize_key(df['Customer Code']) + '|' + '30010176'

        df = df.merge(
            df_customer_mapping[['Cust_CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c']],
            left_on='Cust_CompositeKey',
            right_on='Cust_CompositeKey',
            how="left"
        )

        df["Customer Code"] = df["ASI_CRM_JDE_Cust_No_Formula__c"].astype(str).str.replace(r"\.0$", "", regex=True)
        df.drop(columns=['Cust_CompositeKey', "ASI_CRM_JDE_Cust_No_Formula__c"], inplace=True)

        df_sku_mapping = dfs_mapping["SKU Mapping"]
        df_sku_mapping = df_sku_mapping[[
            "ASI_CRM_Offtake_Product__c", "ASI_CRM_SKU_Code__c", "ASI_CRM_Mapping_Cust_Code__c"
        ]]
        df_sku_mapping['Prod_CompositeKey'] = normalize_key(df_sku_mapping['ASI_CRM_Offtake_Product__c']) + '|' + normalize_key(df_sku_mapping['ASI_CRM_Mapping_Cust_Code__c'])
        df_sku_mapping = df_sku_mapping.drop_duplicates(subset="Prod_CompositeKey")

        df['Prod_CompositeKey'] = normalize_key(df['Product Code']) + '|' + '30010176'

        df = df.merge(
            df_sku_mapping[['Prod_CompositeKey', 'ASI_CRM_SKU_Code__c']],
            left_on='Prod_CompositeKey',
            right_on='Prod_CompositeKey',
            how="left"
        )
        df.insert(df.columns.get_loc("Product Code"), "PRT Product Code", df["ASI_CRM_SKU_Code__c"].astype(str).str.strip())
        df.drop(columns=['Prod_CompositeKey', "ASI_CRM_SKU_Code__c"], inplace=True)

        # Add 4 fixed columns
        df.insert(1, "Col1", "INV")
        df.insert(2, "Col2", "U")
        df.insert(3, "Col3", "30010176")
        df.insert(4, "Col4", "振泰 ON")

        # Optional: Toggle by Month (📅 grouped by available months)
        available_months = sorted(set([d[:6] for d in df["Date"].dropna().astype(str)]))
        month_filter = st.radio("📅 Filter by Month:", ["All"] + available_months)

        if month_filter != "All":
            df = df[df["Date"].astype(str).str.startswith(month_filter)]

        # Final column order without 'Sheet'
        df = df[[
            "Col1", "Col2", "Col3", "Col4",
            "Customer Code", "Customer Name", "Date",
            "PRT Product Code", "Product Code", "Product Name", "Quantity"
        ]]

        st.write("✅ Processed Data Preview:")
        show_mapping_preview(df)

        # Export to Excel (remove first row, no headers)
        output_filename = "30010176_transformation.xlsx"
        df_export = df.copy()
        df_export.to_excel(output_filename, index=False, header=False)

        with open(output_filename, "rb") as f:
            st.download_button(
                label="📥 Download Processed File",
                data=f,
                file_name=output_filename
            )

elif transformation_choice == "30030094 和易 ON":
    raw_data_file = st.file_uploader("Upload Raw Sales Data", type=["xls", "xlsx"], key="heyi_raw")
    mapping_file = st.file_uploader("Upload Mapping File", type=["xls", "xlsx"], key="heyi_mapping")

    if raw_data_file and mapping_file:
        raw_df = pd.read_excel(raw_data_file, sheet_name="Page 1", header=None)

        # Extract depletion rows with context
        extracted_data = []
        product_code = None
        product_name = None

        for idx, row in raw_df.iterrows():
            col0 = str(row[0]) if pd.notna(row[0]) else ""
            col3 = str(row[3]) if pd.notna(row[3]) else ""

            if col0.startswith("產品編號:"):
                product_code = col0.replace("產品編號:", "").strip()

            if col3.startswith("品名規格:"):
                product_name = col3.replace("品名規格:", "").strip()

            if str(row[3]).strip() == "銷貨（庫存）":
                report_date = row[0]
                document_number = row[1]
                customer_name = row[2]
                quantity = row[5]
                customer_code = row[9]

                if all(pd.notna([report_date, document_number, customer_name, quantity, customer_code])):
                    extracted_data.append({
                        "Customer Code": str(customer_code).strip(),
                        "Customer Name": str(customer_name).strip(),
                        "Date": report_date,
                        "Product Code": product_code,
                        "Product Name": product_name,
                        "Quantity": int(quantity),
                        "Document Number": document_number
                    })

        depletion_df = pd.DataFrame(extracted_data)

        # Add fixed columns
        depletion_df.insert(0, "INV", "INV")
        depletion_df.insert(1, "U", "U")
        depletion_df.insert(2, "Customer Group Code", "30030094")
        depletion_df.insert(3, "Customer Group Name", "和易 ON")

        # ✅ Mapping: Customer using Composite Key - filter for 30030094 only
        mapping_customer_all = pd.read_excel(mapping_file, sheet_name="Customer Mapping", dtype=str)
        mapping_customer = mapping_customer_all[mapping_customer_all["ASI_CRM_Mapping_Cust_No__c"].astype(str).str.replace(r"\.0$", "", regex=True) == "30030094"].copy()
        
        mapping_customer['Cust_CompositeKey'] = (
            normalize_key(mapping_customer['ASI_CRM_Offtake_Customer_No__c']) + '|' + normalize_key(mapping_customer['ASI_CRM_Mapping_Cust_No__c'])
        )
        mapping_customer = mapping_customer.drop_duplicates(subset='Cust_CompositeKey')
        
        depletion_df['Cust_CompositeKey'] = (
            normalize_key(depletion_df['Customer Code']) + '|' + '30030094'
        )

        depletion_df = depletion_df.merge(
            mapping_customer[['Cust_CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c']],
            on='Cust_CompositeKey',
            how='left'
        )

        depletion_df["Customer Code"] = depletion_df["ASI_CRM_JDE_Cust_No_Formula__c"].astype(str).str.replace(r"\\.0$", "", regex=True)
        depletion_df.drop(columns=['Cust_CompositeKey', "ASI_CRM_JDE_Cust_No_Formula__c"], inplace=True)

        # ✅ Mapping: SKU using Composite Key - filter for 30030094 only
        mapping_sku_all = pd.read_excel(mapping_file, sheet_name="SKU Mapping", dtype=str)
        mapping_sku = mapping_sku_all[mapping_sku_all["ASI_CRM_Mapping_Cust_Code__c"].astype(str).str.replace(r"\.0$", "", regex=True) == "30030094"].copy()
        
        mapping_sku['Prod_CompositeKey'] = (
            normalize_key(mapping_sku['ASI_CRM_Offtake_Product__c']) + '|' + normalize_key(mapping_sku['ASI_CRM_Mapping_Cust_Code__c'])
        )
        mapping_sku = mapping_sku.drop_duplicates(subset='Prod_CompositeKey')
        
        depletion_df['Prod_CompositeKey'] = (
            normalize_key(depletion_df['Product Code']) + '|' + '30030094'
        )

        depletion_df = depletion_df.merge(
            mapping_sku[['Prod_CompositeKey', 'ASI_CRM_SKU_Code__c']],
            on='Prod_CompositeKey',
            how='left'
        )

        product_index = depletion_df.columns.get_loc("Product Code")
        depletion_df.insert(product_index, "PRT Product Code", depletion_df["ASI_CRM_SKU_Code__c"].astype(str).str.strip())
        depletion_df.drop(columns=['Prod_CompositeKey', "ASI_CRM_SKU_Code__c"], inplace=True)

        # Convert Minguo date to YYYYMMDD
        def convert_minguo_date(date_str):
            try:
                if isinstance(date_str, str) and '/' in date_str:
                    parts = date_str.strip().split('/')
                    year = int(parts[0]) + 1911
                    month = int(parts[1])
                    day = int(parts[2])
                    return f"{year:04d}{month:02d}{day:02d}"
                return date_str
            except:
                return date_str

        depletion_df["Date"] = depletion_df["Date"].apply(convert_minguo_date)

        st.write("✅ Processed Data Preview:")
        show_mapping_preview(depletion_df)

        output_filename = "30030094_transformation.xlsx"
        depletion_df.to_excel(output_filename, index=False, header=False)

        with open(output_filename, "rb") as f:
            st.download_button(label="📥 Download Processed File", data=f, file_name=output_filename)

elif transformation_choice == "33001422 和易 OFF":
    raw_data_file = st.file_uploader("Upload Raw Sales Data", type=["xls", "xlsx"], key="heyi_off_raw")
    mapping_file = st.file_uploader("Upload Mapping File", type=["xls", "xlsx"], key="heyi_off_mapping")

    if raw_data_file and mapping_file:
        raw_df = pd.read_excel(raw_data_file, sheet_name="Page 1", header=None)

        extracted_data = []
        product_code = None
        product_name = None

        for _, row in raw_df.iterrows():
            col0 = str(row[0]) if pd.notna(row[0]) else ""
            col3 = str(row[3]) if pd.notna(row[3]) else ""

            if col0.startswith("產品編號:"):
                product_code = col0.replace("產品編號:", "").strip()

            if col3.startswith("品名規格:"):
                product_name = col3.replace("品名規格:", "").strip()

            if str(row[3]).strip() in ["銷貨（庫存）", "銷貨退回"]:
                report_date = row[0]
                document_number = row[1]
                customer_name = row[2]
                quantity = row[5]
                customer_code = row[9]

                if all(pd.notna([report_date, document_number, customer_name, quantity, customer_code])):
                    qty = int(quantity)
                    if str(row[3]).strip() == "銷貨退回":
                        qty = -qty
                    extracted_data.append({
                        "Customer Code": str(customer_code).strip(),
                        "Customer Name": str(customer_name).strip(),
                        "Date": report_date,
                        "Product Code": product_code,
                        "Product Name": product_name,
                        "Quantity": qty,
                        "Document Number": document_number
                    })

        df_extracted = pd.DataFrame(extracted_data)

        # Add 4 fixed metadata columns
        df_extracted.insert(0, "INV", "INV")
        df_extracted.insert(1, "U", "U")
        df_extracted.insert(2, "Customer Group Code", "33001422")
        df_extracted.insert(3, "Customer Group Name", "和易 OFF")

        # Convert Minguo date to Gregorian
        def convert_minguo_date(date_str):
            try:
                if isinstance(date_str, str) and '/' in date_str:
                    year, month, day = map(int, date_str.split('/'))
                    return f"{year + 1911:04d}{month:02d}{day:02d}"
                return date_str
            except:
                return date_str

        df_extracted["Date"] = df_extracted["Date"].apply(convert_minguo_date)

        # ✅ Customer Mapping using Composite Key - filter for 33001422 only
        mapping_customer_all = pd.read_excel(mapping_file, sheet_name="Customer Mapping", dtype=str)
        mapping_customer = mapping_customer_all[mapping_customer_all["ASI_CRM_Mapping_Cust_No__c"].astype(str).str.replace(r"\.0$", "", regex=True) == "33001422"].copy()
        
        mapping_customer['Cust_CompositeKey'] = (
            normalize_key(mapping_customer['ASI_CRM_Offtake_Customer_No__c']) + '|' + normalize_key(mapping_customer['ASI_CRM_Mapping_Cust_No__c'])
        )
        mapping_customer = mapping_customer.drop_duplicates(subset='Cust_CompositeKey')
        
        df_extracted['Cust_CompositeKey'] = (
            normalize_key(df_extracted['Customer Code']) + '|' + '33001422'
        )

        df_extracted = df_extracted.merge(
            mapping_customer[['Cust_CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c']],
            on='Cust_CompositeKey',
            how='left'
        )

        df_extracted["Customer Code"] = df_extracted["ASI_CRM_JDE_Cust_No_Formula__c"].astype(str).str.replace(r"\.0$", "", regex=True)
        df_extracted.drop(columns=['Cust_CompositeKey', "ASI_CRM_JDE_Cust_No_Formula__c"], inplace=True)

        # ✅ SKU Mapping using Composite Key - filter for 33001422 only
        mapping_sku_all = pd.read_excel(mapping_file, sheet_name="SKU Mapping", dtype=str)
        mapping_sku = mapping_sku_all[mapping_sku_all["ASI_CRM_Mapping_Cust_Code__c"].astype(str).str.replace(r"\.0$", "", regex=True) == "33001422"].copy()
        
        mapping_sku['Prod_CompositeKey'] = (
            normalize_key(mapping_sku['ASI_CRM_Offtake_Product__c']) + '|' + normalize_key(mapping_sku['ASI_CRM_Mapping_Cust_Code__c'])
        )
        mapping_sku = mapping_sku.drop_duplicates(subset='Prod_CompositeKey')
        
        df_extracted['Prod_CompositeKey'] = (
            normalize_key(df_extracted['Product Code']) + '|' + '33001422'
        )

        df_extracted = df_extracted.merge(
            mapping_sku[['Prod_CompositeKey', 'ASI_CRM_SKU_Code__c']],
            on='Prod_CompositeKey',
            how='left'
        )

        product_index = df_extracted.columns.get_loc("Product Code")
        df_extracted.insert(product_index, "PRT Product Code", df_extracted["ASI_CRM_SKU_Code__c"].astype(str).str.strip())
        df_extracted.drop(columns=['Prod_CompositeKey', "ASI_CRM_SKU_Code__c"], inplace=True)

        st.write("✅ Processed Data Preview:")
        show_mapping_preview(df_extracted)

        output_filename = "33001422_transformation.xlsx"
        df_extracted.to_excel(output_filename, index=False, header=False)

        with open(output_filename, "rb") as f:
            st.download_button(label="📥 Download Processed File", data=f, file_name=output_filename)

elif transformation_choice == "30010017 正興(振興)":
    import re
    import pandas as pd
    import streamlit as st

    raw_data_file = st.file_uploader("Upload Raw Sales Data (.xlsx)", type=["xlsx"], key="zhengxing_raw")
    mapping_file = st.file_uploader("Upload Mapping File (.xlsx)", type=["xlsx"], key="zhengxing_mapping")

    if raw_data_file is not None and mapping_file is not None:
        # --- Load raw (Sheet4) ---
        df_raw = pd.read_excel(raw_data_file, sheet_name="Sheet4", header=None)

        def to_int(x):
            try:
                if pd.isna(x): return 0
                return int(float(str(x).strip()))
            except:
                return 0

        records = []
        current_product_code = None
        current_product_name = None
        doc_date = None  # YYYYMMDD (Gregorian)

        for i in range(len(df_raw)):
            row = df_raw.iloc[i]
            c0 = str(row[0]).strip() if pd.notna(row[0]) else ""
            c1 = str(row[1]).strip() if pd.notna(row[1]) else ""
            c2 = row[2] if len(row) > 2 else None   # 銷貨數量
            c3 = row[3] if len(row) > 3 else None   # 退貨數量
            c4 = row[4] if len(row) > 4 else None   # 合計數量

            # Banner date: "貨單日期: 114/07/28 至 114/07/31"  -> use right-side date
            if "貨單日期" in c0 and "至" in c0:
                m = re.search(r"至\s*([0-9]{3})/([0-9]{2})/([0-9]{2})", c0)
                if m:
                    y, mm, dd = map(int, m.groups())
                    doc_date = f"{y + 1911:04d}{mm:02d}{dd:02d}"
                continue

            # Product header: "貨品編號:G0003  貨品名稱:BEEFEATER GIN"
            if "貨品編號" in c0:
                m = re.search(r"貨品編號[:：]\s*([A-Za-z0-9\-]+)", c0)
                n = re.search(r"貨品名稱[:：]\s*(.+)", c0)
                if m: current_product_code = m.group(1).strip()
                if n: current_product_name = n.group(1).strip()
                continue

            # Skip subtotal/total lines
            if c0.startswith("小計") or c0.startswith("合計"):
                continue

            # Data rows: 客戶編號 | 客戶簡稱 | 銷貨數量 | 退貨數量 | 合計數量
            if c0 and c1 and (pd.notna(c2) or pd.notna(c3) or pd.notna(c4)):
                sales = to_int(c2)
                returns = to_int(c3)
                qty = sales - returns
                if qty == 0:
                    # Fallback to 合計數量 if both sides are blank / 0
                    qty = to_int(c4)
                if qty == 0:
                    continue

                records.append([
                    "INV", "U", "30010017", "正興(振興)",
                    c0, c1, doc_date, None,                 # PRT_Product_Code (None if unmapped)
                    current_product_code, current_product_name, qty
                ])

        if not records:
            st.warning("No transactional rows were parsed. Please verify the sheet layout.")
            st.stop()

        df_parsed = pd.DataFrame(records, columns=[
            "Type","Action","GroupCode","GroupName",
            "CustomerCode","CustomerName","Date",
            "PRT_Product_Code","ProductCode","ProductName","Quantity"
        ])

        # --- Load mappings (do not force replacements) ---
        xls_map = pd.ExcelFile(mapping_file)
        cust_map = pd.read_excel(mapping_file, sheet_name="Customer Mapping", dtype=str)
        sku_map  = pd.read_excel(mapping_file, sheet_name="SKU Mapping", dtype=str)

        cust_map["ASI_CRM_Offtake_Customer_No__c"] = cust_map["ASI_CRM_Offtake_Customer_No__c"].astype(str).str.strip()
        sku_map["ASI_CRM_Offtake_Product__c"] = sku_map["ASI_CRM_Offtake_Product__c"].astype(str).str.strip()

        # Customer mapping: replace with JDE when available; otherwise leave BLANK
        cust_map = cust_map[["ASI_CRM_Offtake_Customer_No__c","ASI_CRM_JDE_Cust_No_Formula__c", "ASI_CRM_Mapping_Cust_No__c"]]
        cust_map['Cust_CompositeKey'] = normalize_key(cust_map['ASI_CRM_Offtake_Customer_No__c']) + '|' + normalize_key(cust_map['ASI_CRM_Mapping_Cust_No__c'])
        cust_map = cust_map.drop_duplicates(subset="Cust_CompositeKey")

        df_parsed['Cust_CompositeKey'] = normalize_key(df_parsed['CustomerCode']) + '|' + '30010017'

        df_parsed = df_parsed.merge(
            cust_map[['Cust_CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c']],
            left_on='Cust_CompositeKey',
            right_on='Cust_CompositeKey',
            how="left"
        )
        df_parsed["CustomerCode"] = (
            df_parsed["ASI_CRM_JDE_Cust_No_Formula__c"]
            .fillna("")
            .astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        )
        df_parsed.drop(columns=['Cust_CompositeKey', "ASI_CRM_JDE_Cust_No_Formula__c"], inplace=True)

        # SKU mapping: fill PRT_Product_Code when available; else leave as NaN (do NOT force)
        sku_map = sku_map[["ASI_CRM_Offtake_Product__c","ASI_CRM_SKU_Code__c", "ASI_CRM_Mapping_Cust_Code__c"]]
        sku_map['Prod_CompositeKey'] = normalize_key(sku_map['ASI_CRM_Offtake_Product__c']) + '|' + normalize_key(sku_map['ASI_CRM_Mapping_Cust_Code__c'])
        sku_map = sku_map.drop_duplicates(subset="Prod_CompositeKey")

        df_parsed['Prod_CompositeKey'] = normalize_key(df_parsed['ProductCode']) + '|' + '30010017'

        df_parsed = df_parsed.merge(
            sku_map[['Prod_CompositeKey', 'ASI_CRM_SKU_Code__c']],
            left_on='Prod_CompositeKey',
            right_on='Prod_CompositeKey',
            how="left"
        )
        df_parsed["PRT_Product_Code"] = df_parsed["ASI_CRM_SKU_Code__c"]
        df_parsed.drop(columns=['Prod_CompositeKey', "ASI_CRM_SKU_Code__c"], inplace=True)

        # --- De-duplicate exact duplicates (keep first) ---
        dedup_keys = ["GroupCode","CustomerCode","Date","ProductCode","Quantity"]
        df_final = safe_drop_duplicates(df_parsed, dedup_keys)

        # Final order (no headers / no index on export)
        df_final = df_final[[
            "Type","Action","GroupCode","GroupName",
            "CustomerCode","CustomerName","Date",
            "PRT_Product_Code","ProductCode","ProductName","Quantity"
        ]]

        st.write("✅ Processed Data Preview:")
        show_mapping_preview(df_final)

        # Export: no headers, no index
        output_filename = "30010017 transformation.xlsx"
        df_final.to_excel(output_filename, index=False, header=False)
        with open(output_filename, "rb") as f:
            st.download_button(
                label="📥 Download Processed File",
                data=f,
                file_name=output_filename
            )


elif transformation_choice == "30010031 廣茂隆(八條)":
    import re
    import pandas as pd
    import streamlit as st

    raw_data_file = st.file_uploader("Upload Raw Sales Data (.xlsx)", type=["xlsx"], key="gml_raw")
    mapping_file  = st.file_uploader("Upload Mapping File (.xlsx)", type=["xlsx"], key="gml_mapping")

    if raw_data_file is not None and mapping_file is not None:
        # ---- Load raw (single sheet like '0728-0731') ----
        xls = pd.ExcelFile(raw_data_file)
        sheet_name = xls.sheet_names[0]
        df_raw = pd.read_excel(raw_data_file, sheet_name=sheet_name, header=None)

        # First row is header row
        df_raw.columns = df_raw.iloc[0]
        df_raw = df_raw.iloc[1:].reset_index(drop=True)

        # Standardize columns
        rename_map = {"客戶": "CustomerCode", "客戶名稱": "CustomerName",
                      "品號": "ProductCode", "品名規格": "ProductName", "銷量": "Quantity"}
        df = df_raw.rename(columns=rename_map)[["CustomerCode","CustomerName","ProductCode","ProductName","Quantity"]]

        # Quantity -> int, drop zeros
        def to_int(x):
            try:
                if pd.isna(x): return 0
                return int(float(str(x).strip()))
            except:
                return 0

        df["Quantity"] = df["Quantity"].apply(to_int)
        df = df[df["Quantity"] != 0].copy()

        # Normalize codes to strings (strip possible .0)
        for col in ["CustomerCode","ProductCode"]:
            df[col] = df[col].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)

        # ---- Date from sheet name: e.g. '0728-0731' -> use end date '0731' -> default year 2025 ----
        m = re.match(r"^(\d{2})(\d{2})-(\d{2})(\d{2})$", sheet_name)
        if m:
            mm_end, dd_end = m.group(3), m.group(4)
            year = "2026"  # adjust if you want a parameterized year
            date_val = f"{year}{mm_end}{dd_end}"
        else:
            # fallback: keep blank if the sheet name isn’t in the expected pattern
            date_val = None
        df["Date"] = date_val

        # ---- Load mappings (dtype=str), FILTERED to this wholesaler (30010031) ----
        cust_map = pd.read_excel(mapping_file, sheet_name="Customer Mapping", dtype=str)
        sku_map  = pd.read_excel(mapping_file, sheet_name="SKU Mapping", dtype=str)

        cust_map = cust_map[
            cust_map["ASI_CRM_Mapping_Cust_No__c"].astype(str).str.replace(r"\.0$", "", regex=True) == "30010031"
        ].copy()
        sku_map = sku_map[
            sku_map["ASI_CRM_Mapping_Cust_Code__c"].astype(str).str.replace(r"\.0$", "", regex=True) == "30010031"
        ].copy()

        cust_map["ASI_CRM_Offtake_Customer_No__c"] = cust_map["ASI_CRM_Offtake_Customer_No__c"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        sku_map["ASI_CRM_Offtake_Product__c"] = sku_map["ASI_CRM_Offtake_Product__c"].astype(str).str.strip()

        # ---- Customer mapping (non-forced): use JDE when present, else keep original ----
        cust_map = cust_map[["ASI_CRM_Offtake_Customer_No__c","ASI_CRM_JDE_Cust_No_Formula__c", "ASI_CRM_Mapping_Cust_No__c"]]
        cust_map['Cust_CompositeKey'] = normalize_key(cust_map['ASI_CRM_Offtake_Customer_No__c']) + '|' + normalize_key(cust_map['ASI_CRM_Mapping_Cust_No__c'])
        cust_map = cust_map.drop_duplicates(subset="Cust_CompositeKey")

        df['Cust_CompositeKey'] = normalize_key(df['CustomerCode']) + '|' + '30010031'

        df = df.merge(
            cust_map[['Cust_CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c']],
            left_on='Cust_CompositeKey',
            right_on='Cust_CompositeKey',
            how="left"
        )
        df["CustomerCode"] = (
            df["ASI_CRM_JDE_Cust_No_Formula__c"]
            .fillna("")  # <- key change: no fallback to external code
            .astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        )
        df.drop(columns=['Cust_CompositeKey', "ASI_CRM_JDE_Cust_No_Formula__c"], inplace=True)

        # ---- SKU mapping (non-forced): fill PRT SKU when present, else leave NaN ----
        sku_map = sku_map[["ASI_CRM_Offtake_Product__c","ASI_CRM_SKU_Code__c", "ASI_CRM_Mapping_Cust_Code__c"]]
        sku_map['Prod_CompositeKey'] = normalize_key(sku_map['ASI_CRM_Offtake_Product__c']) + '|' + normalize_key(sku_map['ASI_CRM_Mapping_Cust_Code__c'])
        sku_map = sku_map.drop_duplicates(subset="Prod_CompositeKey")

        df['Prod_CompositeKey'] = normalize_key(df['ProductCode']) + '|' + '30010031'

        df = df.merge(
            sku_map[['Prod_CompositeKey', 'ASI_CRM_SKU_Code__c']],
            left_on='Prod_CompositeKey',
            right_on='Prod_CompositeKey',
            how="left"
        )
        df["PRT_Product_Code"] = df["ASI_CRM_SKU_Code__c"]
        df.drop(columns=['Prod_CompositeKey', "ASI_CRM_SKU_Code__c"], inplace=True)

        # ---- Add metadata columns and order ----
        df.insert(0, "Type", "INV")
        df.insert(1, "Action", "U")
        df.insert(2, "GroupCode", "30010031")
        df.insert(3, "GroupName", "廣茂隆(八條)")

        df_final = df[[
            "Type","Action","GroupCode","GroupName",
            "CustomerCode","CustomerName","Date",
            "PRT_Product_Code","ProductCode","ProductName","Quantity"
        ]].copy()

        # ---- De-duplicate exact duplicates ----
        dedup_keys = ["GroupCode","CustomerCode","Date","ProductCode","Quantity"]
        df_final = safe_drop_duplicates(df_final, dedup_keys)

        # ---- Preview + Export (NO headers, NO index) ----
        st.write("✅ Processed Data Preview:")
        show_mapping_preview(df_final)

        output_filename = "30010031 transformation.xlsx"
        df_final.to_excel(output_filename, index=False, header=False)
        with open(output_filename, "rb") as f:
            st.download_button(
                label="📥 Download Processed File",
                data=f,
                file_name=output_filename
            )
elif transformation_choice == "30020016 日嵩":
    import re
    import pandas as pd
    import streamlit as st

    raw_data_file = st.file_uploader("Upload Raw Sales Data (.xlsx)", type=["xlsx"], key="risong_raw")
    mapping_file  = st.file_uploader("Upload Mapping File (.xlsx)", type=["xlsx"], key="risong_mapping")

    if raw_data_file is not None and mapping_file is not None:
        # ---------- 1) Load & detect header row ----------
        xls = pd.ExcelFile(raw_data_file)
        sheet = xls.sheet_names[0]  # expected 'AAA'
        raw = pd.read_excel(raw_data_file, sheet_name=sheet, header=None)

        header_row_idx = None
        for i in range(min(15, len(raw))):
            row_vals = raw.iloc[i].astype(str).tolist()
            if ("貨號" in row_vals[0]) and ("客戶" in (row_vals[2] if len(row_vals) > 2 else "")):
                header_row_idx = i
                break
        if header_row_idx is None:
            header_row_idx = 3  # fallback if layout shifts

        df = pd.read_excel(raw_data_file, sheet_name=sheet, header=None, skiprows=header_row_idx)
        df.columns = ["ProductCode","ProductName","CustomerCode","CustomerName","FreeQty","SalesQty","ReturnQty","NetQty"]

        # remove lingering column header row if any
        df = df[df["CustomerCode"] != "客戶"].copy()

        # ---------- 2) Numeric casting & keep Net != 0 ----------
        for col in ["FreeQty","SalesQty","ReturnQty","NetQty"]:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
        df = df[df["NetQty"] != 0].copy()

        # ---------- 3) Date from banner line (use END of range) ----------
        row2 = " ".join([str(x) for x in raw.iloc[2].tolist() if pd.notna(x)])
        dates = re.findall(r'(\d{4})/(\d{2})/(\d{2})', row2)
        date_val = None
        if dates:
            y, m, d = dates[-1]                       # end date
            date_val = f"{y}{m}{d}"
        df["Date"] = date_val

        # ---------- 4) Key normalization ----------
        def norm_cust(s: str) -> str:
            s = str(s).strip()
            s = re.sub(r'\.0$', '', s)
            s = s.upper().replace(' ', '')
            return s

        def norm_sku(s: str) -> str:
            s = str(s).strip().upper().replace(' ', '')
            # full-width letters -> half-width (defensive)
            s = s.replace('Ｌ','L').replace('Ａ','A').replace('Ｂ','B')
            return s

        df["CustomerCode_norm"] = df["CustomerCode"].apply(norm_cust)
        df["ProductCode_norm"]  = df["ProductCode"].apply(norm_sku)

        # ---------- 5) Load mappings ----------
        cust_map = pd.read_excel(mapping_file, sheet_name="Customer Mapping", dtype=str)
        sku_map  = pd.read_excel(mapping_file, sheet_name="SKU Mapping", dtype=str)

        # filtered (preferred) + global fallback
        cust_f = cust_map[cust_map["ASI_CRM_Mapping_Cust_No__c"].astype(str).str.replace(r"\.0$", "", regex=True)=="30020016"].copy()
        sku_f  = sku_map[ sku_map["ASI_CRM_Mapping_Cust_Code__c"].astype(str).str.replace(r"\.0$", "", regex=True)=="30020016"].copy()

        # prep normalized key/value frames
        def prep_cust(dfm, group=None):
            out = dfm.copy()
            out["key"] = (out["ASI_CRM_Offtake_Customer_No__c"]
                          .astype(str).str.strip().str.upper()
                          .str.replace(r"\.0$", "", regex=True).str.replace(' ', '', regex=False))
            if group:
                if isinstance(group, str) and group in dfm.columns:
                    out["key"] = out["key"] + '|' + out[group].astype(str)
                else:
                    out["key"] = out["key"] + '|' + str(group)
            out["val"] = out["ASI_CRM_JDE_Cust_No_Formula__c"].astype(str).str.strip()
            return out[["key","val"]]

        def prep_sku(dfm, group=None):
            out = dfm.copy()
            out["key"] = out["ASI_CRM_Offtake_Product__c"].astype(str).str.strip().str.upper().str.replace(' ', '', regex=False)
            if group:
                if isinstance(group, str) and group in dfm.columns:
                    out["key"] = out["key"] + '|' + out[group].astype(str)
                else:
                    out["key"] = out["key"] + '|' + str(group)
            out["val"] = out["ASI_CRM_SKU_Code__c"].astype(str).str.strip()
            return out[["key","val"]]

        cust_f_kv   = prep_cust(cust_f, "30020016")
        cust_all_kv = prep_cust(cust_map, "ASI_CRM_Mapping_Cust_No__c")
        sku_f_kv    = prep_sku(sku_f, "30020016")
        sku_all_kv  = prep_sku(sku_map, "ASI_CRM_Mapping_Cust_Code__c")

        # keep only keys with a SINGLE unique target (avoid fan-out duplicates)
        def unique_only(kv: pd.DataFrame) -> pd.DataFrame:
            g = kv.groupby("key")["val"].nunique().reset_index(name="n")
            uniq_keys = g[g["n"]==1]["key"]
            return kv[kv["key"].isin(uniq_keys)].drop_duplicates(subset=["key"], keep="first")

        cust_f_unique   = unique_only(cust_f_kv)
        cust_all_unique = unique_only(cust_all_kv)
        sku_f_unique    = unique_only(sku_f_kv)
        sku_all_unique  = unique_only(sku_all_kv)

        # dictionaries for fast, one-to-one lookups
        cust_f_dict   = dict(zip(cust_f_unique["key"],   cust_f_unique["val"]))
        cust_all_dict = dict(zip(cust_all_unique["key"], cust_all_unique["val"]))
        sku_f_dict    = dict(zip(sku_f_unique["key"],    sku_f_unique["val"]))
        sku_all_dict  = dict(zip(sku_all_unique["key"],  sku_all_unique["val"]))

        # ---------- 6) Apply mapping WITHOUT forcing, and avoid many-to-one fan-out ----------
        jde_from_filtered = (df["CustomerCode_norm"] + '|30020016').map(cust_f_dict)
        jde_from_global   = df["CustomerCode_norm"].map(cust_all_dict)
        df["CustomerCode_final"] = (
            jde_from_filtered.fillna(jde_from_global).fillna(df["CustomerCode_norm"])
            .astype(str).str.replace(r"\.0$", "", regex=True)
        )

        prt_from_filtered = (df["ProductCode_norm"] + '|30020016').map(sku_f_dict)
        prt_from_global   = df["ProductCode_norm"].map(sku_all_dict)
        df["PRT_Product_Code"] = prt_from_filtered.fillna(prt_from_global)  # leave NaN if still missing

        # ---------- 7) Assemble final & dedup ----------
        df_final = pd.DataFrame({
            "Type": "INV",
            "Action": "U",
            "GroupCode": "30020016",
            "GroupName": "日嵩",
            "CustomerCode": df["CustomerCode_final"],
            "CustomerName": df["CustomerName"],
            "Date": df["Date"],
            "PRT_Product_Code": df["PRT_Product_Code"],
            "ProductCode": df["ProductCode_norm"],
            "ProductName": df["ProductName"],
            "Quantity": df["NetQty"].astype(int)
        })

        # remove exact duplicates; this plus unique-only mapping prevents the “same row repeated 5 times” issue
        dedup_keys = ["GroupCode","CustomerCode","Date","ProductCode","Quantity"]
        df_final = safe_drop_duplicates(df_final, dedup_keys)

        # ---------- 8) Preview & export (no headers / no index) ----------
        st.write("✅ Processed Data Preview:")
        show_mapping_preview(df_final)

        output_filename = "30020016 transformation.xlsx"
        df_final.to_excel(output_filename, index=False, header=False)
        with open(output_filename, "rb") as f:
            st.download_button(label="📥 Download Processed File", data=f, file_name=output_filename)
          
elif transformation_choice == "30020027 榮好(實儀)":
    import re
    import pandas as pd
    import streamlit as st

    raw_data_file = st.file_uploader("Upload Raw Sales Data (.xlsx)", type=["xlsx"], key="ronghao_raw")
    mapping_file  = st.file_uploader("Upload Mapping File (.xlsx)", type=["xlsx"], key="ronghao_mapping")

    if raw_data_file is not None and mapping_file is not None:
        # ---- 1) Load primary sheet (e.g., '20250317-20250322') ----
        xls = pd.ExcelFile(raw_data_file)
        sheet = xls.sheet_names[0]
        df_raw = pd.read_excel(raw_data_file, sheet_name=sheet, header=None)

        # First row is the header row
        df_raw.columns = df_raw.iloc[0]
        df_body = df_raw.iloc[1:].reset_index(drop=True)

        # Standardize expected columns
        rename_map = {
            "客戶代碼": "CustomerCode",
            "客戶名稱": "CustomerName",
            "產品代號": "ProductCode",
            "品名規格": "ProductName",
            "銷量":   "Quantity",
        }
        df = df_body.rename(columns=rename_map)[["CustomerCode","CustomerName","ProductCode","ProductName","Quantity"]]

        # 2) Forward-fill customer code/name for continuation rows
        df["CustomerCode"] = df["CustomerCode"].ffill()
        df["CustomerName"] = df["CustomerName"].ffill()

        # 3) Quantity -> int, keep only non-zero
        df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce").fillna(0).astype(int)
        df = df[df["Quantity"] != 0].copy()

        # 4) Normalize keys
        def norm_cust(s: str) -> str:
            s = str(s).strip()
            s = re.sub(r"\.0$", "", s)
            return s

        def norm_sku(s: str) -> str:
            return str(s).strip().upper()

        df["CustomerCode_norm"] = df["CustomerCode"].apply(norm_cust)
        df["ProductCode_norm"]  = df["ProductCode"].apply(norm_sku)

        # 5) Date from sheet name: 'YYYYMMDD-YYYYMMDD' -> use END date
        m = re.match(r"^(\d{8})-(\d{8})$", sheet)
        date_val = m.group(2) if m else None
        df["Date"] = date_val

        # ---- 6) Load mappings using Composite Keys ----
        cust_map = pd.read_excel(mapping_file, sheet_name="Customer Mapping", dtype=str)
        sku_map  = pd.read_excel(mapping_file, sheet_name="SKU Mapping", dtype=str)

        # Customer mapping
        df_customer_mapping = cust_map[cust_map["ASI_CRM_Mapping_Cust_No__c"].astype(str).str.replace(r"\.0$", "", regex=True) == "30020027"].copy()
        df_customer_mapping['CompositeKey'] = normalize_key(df_customer_mapping['ASI_CRM_Offtake_Customer_No__c']) + '|' + normalize_key(df_customer_mapping['ASI_CRM_Mapping_Cust_No__c'])
        df_customer_mapping = df_customer_mapping.drop_duplicates(subset=['CompositeKey'])

        df['Cust_CompositeKey'] = normalize_key(df['CustomerCode_norm']) + '|' + '30020027'

        df = df.merge(
            df_customer_mapping[['CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c']],
            left_on='Cust_CompositeKey',
            right_on='CompositeKey',
            how='left'
        )

        df["CustomerCode_final"] = df["ASI_CRM_JDE_Cust_No_Formula__c"].fillna(df["CustomerCode_norm"]).astype(str).str.replace(r"\.0$", "", regex=True)
        df.drop(columns=['Cust_CompositeKey', 'CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c'], inplace=True)

        # SKU mapping
        df_sku_mapping = sku_map[sku_map["ASI_CRM_Mapping_Cust_Code__c"].astype(str).str.replace(r"\.0$", "", regex=True) == "30020027"].copy()
        df_sku_mapping['CompositeKey'] = normalize_key(df_sku_mapping['ASI_CRM_Offtake_Product__c']) + '|' + normalize_key(df_sku_mapping['ASI_CRM_Mapping_Cust_Code__c'])
        df_sku_mapping = df_sku_mapping.drop_duplicates(subset=['CompositeKey'])

        df['Prod_CompositeKey'] = normalize_key(df['ProductCode_norm']) + '|' + '30020027'

        df = df.merge(
            df_sku_mapping[['CompositeKey', 'ASI_CRM_SKU_Code__c']],
            left_on='Prod_CompositeKey',
            right_on='CompositeKey',
            how='left'
        )

        df["PRT_Product_Code"] = df["ASI_CRM_SKU_Code__c"]
        df.drop(columns=['Prod_CompositeKey', 'CompositeKey', 'ASI_CRM_SKU_Code__c'], inplace=True)

        # 8) Assemble final ordered frame
        df_final = pd.DataFrame({
            "Type": "INV",
            "Action": "U",
            "GroupCode": "30020027",
            "GroupName": "榮好(實儀)",
            "CustomerCode": df["CustomerCode_final"],
            "CustomerName": df["CustomerName"],
            "Date": df["Date"],
            "PRT_Product_Code": df["PRT_Product_Code"],
            "ProductCode": df["ProductCode_norm"],
            "ProductName": df["ProductName"],
            "Quantity": df["Quantity"],
        })

        # 9) De-duplicate exact duplicates
        dedup_keys = ["GroupCode","CustomerCode","Date","ProductCode","Quantity"]
        df_final = safe_drop_duplicates(df_final, dedup_keys)

        # 10) Preview + Export (NO headers / NO index)
        st.write("✅ Processed Data Preview:")
        show_mapping_preview(df_final)

        output_filename = "30020027 transformation.xlsx"
        df_final.to_excel(output_filename, index=False, header=False)
        with open(output_filename, "rb") as f:
            st.download_button(
                label="📥 Download Processed File",
                data=f,
                file_name=output_filename
            )

elif transformation_choice == "30020180 暐倫 OFF":
    import re
    import pandas as pd
    import streamlit as st

    raw_data_file = st.file_uploader("Upload Raw Sales Data (.xlsx)", type=["xlsx"], key="weilen_off_raw")
    mapping_file  = st.file_uploader("Upload Mapping File (.xlsx)", type=["xlsx"], key="weilen_off_mapping")

    if raw_data_file is not None and mapping_file is not None:
        # ---------- 1) Load raw (first row is header) ----------
        xls = pd.ExcelFile(raw_data_file)
        sheet = xls.sheet_names[0]  # e.g., '工作表1'
        df_raw = pd.read_excel(raw_data_file, sheet_name=sheet, header=None)
        df_raw.columns = df_raw.iloc[0]
        df = df_raw.iloc[1:].reset_index(drop=True)

        # Standardize expected columns (defensive rename)
        rename = {
            "銷貨單號": "DocumentNo",
            "銷貨日期": "DateRaw",
            "客戶代號": "CustomerCode",
            "客戶名稱": "CustomerName",
            "產品編號": "ProductCode",
            "產品名稱": "ProductName",
            "數量":    "Quantity",
        }
        df = df.rename(columns=rename)

        # Keep only needed columns if they exist
        cols_needed = ["DateRaw","CustomerCode","CustomerName","ProductCode","ProductName","Quantity"]
        df = df[[c for c in cols_needed if c in df.columns]].copy()

        # ---------- 2) Date → YYYYMMDD ----------
        def to_yyyymmdd(x):
            # try pandas first (handles Excel serials, datetime, strings)
            try:
                return pd.to_datetime(x).strftime("%Y%m%d")
            except Exception:
                s = str(x)
                m = re.search(r"(\d{4})[/-](\d{2})[/-](\d{2})", s)
                if m:
                    return f"{m.group(1)}{m.group(2)}{m.group(3)}"
                return None

        df["Date"] = df["DateRaw"].apply(to_yyyymmdd) if "DateRaw" in df.columns else None

        # ---------- 3) Quantity → int; keep only non-zero ----------
        df["Quantity"] = pd.to_numeric(df.get("Quantity", 0), errors="coerce").fillna(0).astype(int)
        df = df[df["Quantity"] != 0].copy()

        # ---------- 4) Normalize keys ----------
        def norm_cust(s: str) -> str:
            s = str(s).strip()
            s = re.sub(r"\.0$", "", s)
            return s

        def norm_sku(s: str) -> str:
            return str(s).strip().upper()

        df["CustomerCode_norm"] = df.get("CustomerCode", "").apply(norm_cust)
        df["ProductCode_norm"]  = df.get("ProductCode", "").apply(norm_sku)

        # ---------- 5) Load mappings ----------
        cust_map = pd.read_excel(mapping_file, sheet_name="Customer Mapping", dtype=str)
        sku_map  = pd.read_excel(mapping_file, sheet_name="SKU Mapping", dtype=str)

        # Prefer mappings filtered to this wholesaler; fallback to global
        cust_f = cust_map[cust_map["ASI_CRM_Mapping_Cust_No__c"].astype(str).str.replace(r"\.0$", "", regex=True) == "30020180"].copy()
        sku_f  = sku_map[ sku_map["ASI_CRM_Mapping_Cust_Code__c"].astype(str).str.replace(r"\.0$", "", regex=True) == "30020180"].copy()

        def prep_cust(dfm: pd.DataFrame, group=None) -> pd.DataFrame:
            out = dfm.copy()
            out["key"] = (
                out["ASI_CRM_Offtake_Customer_No__c"]
                .astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
            )
            if group:
                if isinstance(group, str) and group in dfm.columns:
                    out["key"] = out["key"] + '|' + out[group].astype(str)
                else:
                    out["key"] = out["key"] + '|' + str(group)
            out["val"] = out["ASI_CRM_JDE_Cust_No_Formula__c"].astype(str).str.strip()
            return out[["key","val"]]

        def prep_sku(dfm: pd.DataFrame, group=None) -> pd.DataFrame:
            out = dfm.copy()
            out["key"] = (
                out["ASI_CRM_Offtake_Product__c"]
                .astype(str).str.strip().str.upper()
            )
            if group:
                if isinstance(group, str) and group in dfm.columns:
                    out["key"] = out["key"] + '|' + out[group].astype(str)
                else:
                    out["key"] = out["key"] + '|' + str(group)
            out["val"] = out["ASI_CRM_SKU_Code__c"].astype(str).str.strip()
            return out[["key","val"]]

        # keep only one-to-one keys to avoid fan-out duplicates
        def unique_only(kv: pd.DataFrame) -> pd.DataFrame:
            g = kv.groupby("key")["val"].nunique().reset_index(name="n")
            uniq = g[g["n"] == 1]["key"]
            return kv[kv["key"].isin(uniq)].drop_duplicates(subset=["key"], keep="first")

        cust_f_kv    = unique_only(prep_cust(cust_f, "30020180"))
        cust_all_kv  = unique_only(prep_cust(cust_map, "ASI_CRM_Mapping_Cust_No__c"))
        sku_f_kv     = unique_only(prep_sku(sku_f, "30020180"))
        sku_all_kv   = unique_only(prep_sku(sku_map, "ASI_CRM_Mapping_Cust_Code__c"))

        cust_f_dict   = dict(zip(cust_f_kv["key"],   cust_f_kv["val"]))
        cust_all_dict = dict(zip(cust_all_kv["key"], cust_all_kv["val"]))
        sku_f_dict    = dict(zip(sku_f_kv["key"],    sku_f_kv["val"]))
        sku_all_dict  = dict(zip(sku_all_kv["key"],  sku_all_kv["val"]))

        # ---------- 6) Apply mapping (non-forced, unique-only) ----------
        jde_from_filtered = (df["CustomerCode_norm"] + '|30020180').map(cust_f_dict)
        jde_from_global   = df["CustomerCode_norm"].map(cust_all_dict)
        df["CustomerCode_final"] = (
            jde_from_filtered.fillna(jde_from_global).fillna(df["CustomerCode_norm"])
            .astype(str).str.replace(r"\.0$", "", regex=True)
        )

        prt_from_filtered = (df["ProductCode_norm"] + '|30020180').map(sku_f_dict)
        prt_from_global   = df["ProductCode_norm"].map(sku_all_dict)
        df["PRT_Product_Code"] = prt_from_filtered.fillna(prt_from_global)  # leave NaN if still missing

        # ---------- 7) Assemble final ordered frame ----------
        df_final = pd.DataFrame({
            "Type": "INV",
            "Action": "U",
            "GroupCode": "30020180",
            "GroupName": "暐倫 OFF",
            "CustomerCode": df["CustomerCode_final"],
            "CustomerName": df.get("CustomerName", ""),
            "Date": df["Date"],
            "PRT_Product_Code": df["PRT_Product_Code"],
            "ProductCode": df["ProductCode_norm"],
            "ProductName": df.get("ProductName", ""),
            "Quantity": df["Quantity"],
        })

        # ---------- 8) De-duplicate exact duplicates ----------
        dedup_keys = ["GroupCode","CustomerCode","Date","ProductCode","Quantity"]
        df_final = safe_drop_duplicates(df_final, dedup_keys)

        # ---------- 9) Preview & export (no headers / no index) ----------
        st.write("✅ Processed Data Preview:")
        show_mapping_preview(df_final)

        output_filename = "30020180 transformation.xlsx"
        df_final.to_excel(output_filename, index=False, header=False)
        with open(output_filename, "rb") as f:
            st.download_button(
                label="📥 Download Processed File",
                data=f,
                file_name=output_filename
            )
elif transformation_choice == "30020203 玄星 OFF":
    import re
    import pandas as pd
    import streamlit as st

    raw_data_file = st.file_uploader("Upload Raw Sales Data (.xlsx)", type=["xlsx"], key="xuanxing_off_raw")
    mapping_file  = st.file_uploader("Upload Mapping File (.xlsx)", type=["xlsx"], key="xuanxing_off_mapping")

    if raw_data_file is not None and mapping_file is not None:
        # ---------------------------
        # Helpers
        # ---------------------------
        def minguo_to_yyyymmdd(val):
            if pd.isna(val):
                return None
            s = str(val).strip()
            try:
                y, m, d = s.split("/")
                y, m, d = int(y), int(m), int(d)
                if y < 1911: y += 1911
                return f"{y:04d}{m:02d}{d:02d}"
            except Exception:
                try:
                    return pd.to_datetime(s).strftime("%Y%m%d")
                except Exception:
                    return None

        def to_int(x):
            try: return int(float(x))
            except: return 0

        def norm_cust(s: str) -> str:
            s = str(s).strip().upper().replace(" ", "")
            return re.sub(r"\.0$", "", s)

        def norm_sku(s: str) -> str:
            return str(s).strip().upper()

        # ---------------------------
        # 1) Load all monthly sheets named like 11401..11412
        # ---------------------------
        xls = pd.ExcelFile(raw_data_file)
        month_sheets = [s for s in xls.sheet_names if re.fullmatch(r"\d{5}", s)]

        def extract_month(sheet_name: str) -> pd.DataFrame:
            df = pd.read_excel(raw_data_file, sheet_name=sheet_name, header=None)

            # find header row where C="客戶編號", D="客戶簡稱", E="產品編號"
            header_idx = None
            for i in range(min(25, len(df))):
                c = str(df.iat[i, 2]).strip() if df.shape[1] > 2 else ""
                d = str(df.iat[i, 3]).strip() if df.shape[1] > 3 else ""
                e = str(df.iat[i, 4]).strip() if df.shape[1] > 4 else ""
                if c == "客戶編號" and d == "客戶簡稱" and e == "產品編號":
                    header_idx = i
                    break
            if header_idx is None:
                return pd.DataFrame()

            rows = []
            for r in range(header_idx + 1, len(df)):
                if str(df.iat[r, 0]).strip() == "合計":
                    break

                date_cell = df.iat[r, 0]
                cust_code = df.iat[r, 2]
                cust_name = df.iat[r, 3]
                prod_code = df.iat[r, 4]
                prod_name = df.iat[r, 5]
                sales_qty = df.iat[r, 6]
                free_qty  = df.iat[r, 7] if df.shape[1] > 7 else 0

                if pd.isna(prod_code) and pd.isna(prod_name) and pd.isna(cust_code):
                    continue

                qty = to_int(sales_qty) + to_int(free_qty)
                if qty == 0:
                    continue

                rows.append({
                    "Date": minguo_to_yyyymmdd(date_cell),
                    "CustomerCode": cust_code,
                    "CustomerName": cust_name,
                    "ProductCode": prod_code,
                    "ProductName": prod_name,
                    "Quantity": qty
                })
            return pd.DataFrame(rows)

        df_all = pd.concat([extract_month(s) for s in month_sheets], ignore_index=True)

        if df_all.empty:
            st.warning("No valid rows found across monthly tabs.")
            st.stop()

        # ---------------------------
        # 2) Normalize + month key
        # ---------------------------
        df_all["CustomerCode_norm"] = df_all["CustomerCode"].apply(norm_cust)
        df_all["ProductCode_norm"]  = df_all["ProductCode"].apply(norm_sku)
        df_all["Month"] = df_all["Date"].astype(str).str[:6]  # YYYYMM

        # ---------------------------
        # 3) Load mappings (unique-only; prefer filtered, then global)
        # ---------------------------
        cust_map = pd.read_excel(mapping_file, sheet_name="Customer Mapping", dtype=str)
        sku_map  = pd.read_excel(mapping_file, sheet_name="SKU Mapping", dtype=str)

        cust_f = cust_map[cust_map["ASI_CRM_Mapping_Cust_No__c"].astype(str).str.replace(r"\.0$", "", regex=True) == "30020203"].copy()
        sku_f  = sku_map[ sku_map["ASI_CRM_Mapping_Cust_Code__c"].astype(str).str.replace(r"\.0$", "", regex=True) == "30020203"].copy()

        def prep_cust(dfm, group=None):
            out = dfm.copy()
            out["key"] = (out["ASI_CRM_Offtake_Customer_No__c"].astype(str)
                          .str.strip().str.upper().str.replace(r"\.0$", "", regex=True).str.replace(" ", "", regex=False))
            if group:
                if isinstance(group, str) and group in dfm.columns:
                    out["key"] = out["key"] + '|' + out[group].astype(str)
                else:
                    out["key"] = out["key"] + '|' + str(group)
            out["val"] = out["ASI_CRM_JDE_Cust_No_Formula__c"].astype(str).str.strip()
            return out[["key","val"]]

        def prep_sku(dfm, group=None):
            out = dfm.copy()
            out["key"] = out["ASI_CRM_Offtake_Product__c"].astype(str).str.strip().str.upper()
            if group:
                if isinstance(group, str) and group in dfm.columns:
                    out["key"] = out["key"] + '|' + out[group].astype(str)
                else:
                    out["key"] = out["key"] + '|' + str(group)
            out["val"] = out["ASI_CRM_SKU_Code__c"].astype(str).str.strip()
            return out[["key","val"]]

        def unique_only(kv: pd.DataFrame) -> pd.DataFrame:
            g = kv.groupby("key")["val"].nunique().reset_index(name="n")
            uniq = g[g["n"] == 1]["key"]
            return kv[kv["key"].isin(uniq)].drop_duplicates(subset=["key"], keep="first")

        cust_f_dict   = dict(zip(unique_only(prep_cust(cust_f, "30020203"))["key"],   unique_only(prep_cust(cust_f, "30020203"))["val"]))
        cust_all_dict = dict(zip(unique_only(prep_cust(cust_map, "ASI_CRM_Mapping_Cust_No__c"))["key"], unique_only(prep_cust(cust_map, "ASI_CRM_Mapping_Cust_No__c"))["val"]))
        sku_f_dict    = dict(zip(unique_only(prep_sku(sku_f, "30020203"))["key"],     unique_only(prep_sku(sku_f, "30020203"))["val"]))
        sku_all_dict  = dict(zip(unique_only(prep_sku(sku_map, "ASI_CRM_Mapping_Cust_Code__c"))["key"],   unique_only(prep_sku(sku_map, "ASI_CRM_Mapping_Cust_Code__c"))["val"]))

        # ---------------------------
        # 4) Apply mapping
        #     CHANGE: if no mapping, leave CustomerCode blank (not original)
        # ---------------------------
        jde_from_filtered = (df_all["CustomerCode_norm"] + '|30020203').map(cust_f_dict)
        jde_from_global   = df_all["CustomerCode_norm"].map(cust_all_dict)
        mapped_jde        = jde_from_filtered.combine_first(jde_from_global)
        df_all["CustomerCode_final"] = mapped_jde.fillna("")  # blank when unmapped

        prt_from_filtered = (df_all["ProductCode_norm"] + '|30020203').map(sku_f_dict)
        prt_from_global   = df_all["ProductCode_norm"].map(sku_all_dict)
        df_all["PRT_Product_Code"] = prt_from_filtered.fillna(prt_from_global)  # leave NaN if missing

        # ---------------------------
        # 5) Build final frame (all months), de-dupe
        # ---------------------------
        df_all_final = pd.DataFrame({
            "Type": "INV",
            "Action": "U",
            "GroupCode": "30020203",
            "GroupName": "玄星 OFF",
            "CustomerCode": df_all["CustomerCode_final"],
            "CustomerName": df_all["CustomerName"],
            "Date": df_all["Date"],
            "PRT_Product_Code": df_all["PRT_Product_Code"],
            "ProductCode": df_all["ProductCode_norm"],
            "ProductName": df_all["ProductName"],
            "Quantity": df_all["Quantity"].astype(int),
            "Month": df_all["Month"],
        })

        dedup_keys = ["GroupCode","CustomerCode","Date","ProductCode","Quantity"]
        df_all_final = safe_drop_duplicates(df_all_final, dedup_keys)

        # ---------------------------
        # 6) UI: Toggle by Month (📅)
        # ---------------------------
        available_months = sorted(df_all_final["Month"].dropna().astype(str).unique().tolist())
        month_filter = st.radio("📅 Filter by Month:", ["All"] + available_months, index=0)

        if month_filter != "All":
            df_view = df_all_final[df_all_final["Month"] == month_filter].copy()
        else:
            df_view = df_all_final.copy()

        # ---------------------------
        # 7) Mapping status preview
        # ---------------------------
        customer_unmapped_mask = (
            df_view["CustomerCode"].fillna("").astype(str).str.strip().eq("")
        )
        sku_unmapped_mask = (
            df_view["PRT_Product_Code"].fillna("").astype(str).str.strip().eq("")
        )

        df_view["CustomerMappingStatus"] = customer_unmapped_mask.map(
            {True: "Unmapped", False: "Mapped"}
        )
        df_view["SKUMappingStatus"] = sku_unmapped_mask.map(
            {True: "Unmapped", False: "Mapped"}
        )
        df_view["OverallMappingStatus"] = "Fully Mapped"
        df_view.loc[
            customer_unmapped_mask & ~sku_unmapped_mask,
            "OverallMappingStatus",
        ] = "Customer Unmapped"
        df_view.loc[
            ~customer_unmapped_mask & sku_unmapped_mask,
            "OverallMappingStatus",
        ] = "SKU Unmapped"
        df_view.loc[
            customer_unmapped_mask & sku_unmapped_mask,
            "OverallMappingStatus",
        ] = "Customer and SKU Unmapped"

        both_unmapped_mask = customer_unmapped_mask & sku_unmapped_mask
        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
        metric_col1.metric("Total Rows", len(df_view))
        metric_col2.metric("Unmapped Customers", int(customer_unmapped_mask.sum()))
        metric_col3.metric("Unmapped SKUs", int(sku_unmapped_mask.sum()))
        metric_col4.metric("Both Unmapped", int(both_unmapped_mask.sum()))

        display_columns = [
            "Type","Action","GroupCode","GroupName",
            "CustomerCode","CustomerName","Date",
            "PRT_Product_Code","ProductCode","ProductName","Quantity",
            "CustomerMappingStatus","SKUMappingStatus","OverallMappingStatus"
        ]

        st.write("✅ Processed Data Preview with Mapping Status:")
        st.dataframe(df_view[display_columns], use_container_width=True)

        with st.expander(
            "⚠️ Unmapped Customer Details",
            expanded=bool(customer_unmapped_mask.any()),
        ):
            unmapped_customer_view = (
                df_view.loc[
                    customer_unmapped_mask,
                    ["CustomerName", "CustomerCode", "Date", "Month"],
                ]
                .drop_duplicates()
                .sort_values(["CustomerName", "Date"])
                .reset_index(drop=True)
            )
            if unmapped_customer_view.empty:
                st.success("All customers are mapped for the selected month.")
            else:
                st.dataframe(unmapped_customer_view, use_container_width=True)

        with st.expander(
            "⚠️ Unmapped SKU Details",
            expanded=bool(sku_unmapped_mask.any()),
        ):
            unmapped_sku_view = (
                df_view.loc[
                    sku_unmapped_mask,
                    ["ProductCode", "ProductName", "PRT_Product_Code", "Date", "Month"],
                ]
                .drop_duplicates()
                .sort_values(["ProductCode", "Date"])
                .reset_index(drop=True)
            )
            if unmapped_sku_view.empty:
                st.success("All SKUs are mapped for the selected month.")
            else:
                st.dataframe(unmapped_sku_view, use_container_width=True)

        with st.expander(
            "🚨 Customer and SKU Both Unmapped",
            expanded=bool(both_unmapped_mask.any()),
        ):
            both_unmapped_view = df_view.loc[
                both_unmapped_mask,
                [
                    "CustomerName", "ProductCode", "ProductName",
                    "Quantity", "Date", "Month",
                ],
            ].reset_index(drop=True)
            if both_unmapped_view.empty:
                st.success("No rows have both customer and SKU unmapped.")
            else:
                st.warning(
                    f"{len(both_unmapped_view)} rows have both mappings missing. "
                    "These rows are retained in the export."
                )
                st.dataframe(both_unmapped_view, use_container_width=True)

        # Export remains in the original 11-column format.
        export_columns = [
            "Type","Action","GroupCode","GroupName",
            "CustomerCode","CustomerName","Date",
            "PRT_Product_Code","ProductCode","ProductName","Quantity"
        ]
        df_export = df_view[export_columns].copy()

        # ---------------------------
        # 8) Export selection (no headers / no index)
        # ---------------------------
        out_name = "30020203_玄星OFF_all_months.xlsx" if month_filter == "All" else f"30020203_玄星OFF_{month_filter}.xlsx"
        df_export.to_excel(out_name, index=False, header=False)
        with open(out_name, "rb") as f:
            st.download_button(label="📥 Download Selected Month", data=f, file_name=out_name)

elif transformation_choice == "30020216 久悅貿易":
    import re
    import pandas as pd
    import streamlit as st

    raw_data_file = st.file_uploader("Upload Raw Sales Data (.xlsx)", type=["xlsx"], key="jiuyue_raw")
    mapping_file  = st.file_uploader("Upload Mapping File (.xlsx)", type=["xlsx"], key="jiuyue_mapping")

    if raw_data_file is not None and mapping_file is not None:
        # ---------- 1) Pick a YYYYMM sheet if present ----------
        xls = pd.ExcelFile(raw_data_file)
        month_like = [s for s in xls.sheet_names if re.fullmatch(r"\d{6}", s)]
        sheet = month_like[0] if month_like else xls.sheet_names[0]
        df_raw = pd.read_excel(raw_data_file, sheet_name=sheet, header=None)

        # ---------- 2) Helpers ----------
        def minguo_to_yyyymmdd(s):
            if pd.isna(s): 
                return None
            try:
                y, m, d = str(s).strip().split("/")
                y, m, d = int(y), int(m), int(d)
                if y < 1911: y += 1911
                return f"{y:04d}{m:02d}{d:02d}"
            except Exception:
                return None

        def parse_customer(line: str):
            s = re.sub(r'[\u200b\ufeff]', '', line)
            s = re.sub(r'\s+', ' ', s)
            m = re.search(r'客戶簡稱[:：]\s*([A-Z0-9\-]+)\s+(.+?)(?:\s+電\s*話|$)', s)
            if m:
                return m.group(1).strip(), m.group(2).strip()
            return None, None

        def last_code_token(name: str):
            toks = str(name).strip().split()
            if toks:
                tail = toks[-1]
                if re.fullmatch(r"[A-Za-z0-9\-]+", tail):
                    return tail
            return ""

        # ---------- 3) Extract rows ----------
        records = []
        current_cust_code = None
        current_cust_name = None
        current_date = None

        for i in range(len(df_raw)):
            c0 = df_raw.iat[i, 0]
            c1 = df_raw.iat[i, 1] if df_raw.shape[1] > 1 else None   # ← Document No
            c2 = df_raw.iat[i, 2] if df_raw.shape[1] > 2 else None   # Name
            c3 = df_raw.iat[i, 3] if df_raw.shape[1] > 3 else None   # Qty

            # New customer block
            if isinstance(c0, str) and c0.strip().startswith("客戶簡稱"):
                code, name = parse_customer(c0)
                if code:
                    current_cust_code = code
                    current_cust_name = name
                continue

            # Skip headers/totals
            if str(c0).strip() in ["單據日期", "合    計：", "合計", "合    計:"]:
                continue

            # Date line
            if isinstance(c0, str) and re.match(r"^\d{3}/\d{2}/\d{2}$", c0.strip()):
                current_date = minguo_to_yyyymmdd(c0.strip())

            # Product rows: robust qty parse (handles "3.00" strings)
            prod_name = c2 if isinstance(c2, str) else (str(c2) if pd.notna(c2) else None)
            qty = pd.to_numeric(c3, errors="coerce")
            if prod_name and pd.notna(qty):
                qty = int(float(qty))
                if qty == 0:
                    continue
                prod_code = last_code_token(prod_name)
                records.append({
                    "DocumentNo": c1,                         # NEW
                    "CustomerCode_ext": current_cust_code,    # keep external for de-dup only
                    "CustomerName": current_cust_name,
                    "Date": current_date,
                    "ProductCode": prod_code,
                    "ProductName": prod_name,
                    "Quantity": qty
                })

        if not records:
            st.warning("No valid rows found.")
            st.stop()

        df_rec = pd.DataFrame(records)

        # ---------- 4) Normalize keys ----------
        def norm_cust(s: str) -> str:
            s = str(s).strip().upper().replace(" ", "")
            return re.sub(r"\.0$", "", s)

        def norm_sku(s: str) -> str:
            return str(s).strip().upper()

        df_rec["CustomerCode_norm"] = df_rec["CustomerCode_ext"].apply(norm_cust)
        df_rec["ProductCode_norm"]  = df_rec["ProductCode"].apply(norm_sku)

        # ---------- 5) Load mappings (unique-only; prefer filtered, then global) ----------
        cust_map = pd.read_excel(mapping_file, sheet_name="Customer Mapping", dtype=str)
        sku_map  = pd.read_excel(mapping_file, sheet_name="SKU Mapping", dtype=str)

        cust_f = cust_map[cust_map["ASI_CRM_Mapping_Cust_No__c"].astype(str).str.replace(r"\.0$", "", regex=True) == "30020216"].copy()
        sku_f  = sku_map[ sku_map["ASI_CRM_Mapping_Cust_Code__c"].astype(str).str.replace(r"\.0$", "", regex=True) == "30020216"].copy()

        def prep_cust(dfm: pd.DataFrame, group=None) -> pd.DataFrame:
            out = dfm.copy()
            out["key"] = (out["ASI_CRM_Offtake_Customer_No__c"].astype(str)
                          .str.strip().str.upper().str.replace(r"\.0$", "", regex=True)
                          .str.replace(" ", "", regex=False))
            if group:
                if isinstance(group, str) and group in dfm.columns:
                    out["key"] = out["key"] + '|' + out[group].astype(str)
                else:
                    out["key"] = out["key"] + '|' + str(group)
            out["val"] = out["ASI_CRM_JDE_Cust_No_Formula__c"].astype(str).str.strip()
            return out[["key","val"]]

        def prep_sku(dfm: pd.DataFrame, group=None) -> pd.DataFrame:
            out = dfm.copy()
            out["key"] = out["ASI_CRM_Offtake_Product__c"].astype(str).str.strip().str.upper()
            if group:
                if isinstance(group, str) and group in dfm.columns:
                    out["key"] = out["key"] + '|' + out[group].astype(str)
                else:
                    out["key"] = out["key"] + '|' + str(group)
            out["val"] = out["ASI_CRM_SKU_Code__c"].astype(str).str.strip()
            return out[["key","val"]]

        def unique_only(kv: pd.DataFrame) -> pd.DataFrame:
            g = kv.groupby("key")["val"].nunique().reset_index(name="n")
            uniq = g[g["n"] == 1]["key"]
            return kv[kv["key"].isin(uniq)].drop_duplicates(subset=["key"], keep="first")

        cust_f_dict   = dict(zip(unique_only(prep_cust(cust_f, "30020216"))["key"],   unique_only(prep_cust(cust_f, "30020216"))["val"]))
        cust_all_dict = dict(zip(unique_only(prep_cust(cust_map, "ASI_CRM_Mapping_Cust_No__c"))["key"], unique_only(prep_cust(cust_map, "ASI_CRM_Mapping_Cust_No__c"))["val"]))
        sku_f_dict    = dict(zip(unique_only(prep_sku(sku_f, "30020216"))["key"],     unique_only(prep_sku(sku_f, "30020216"))["val"]))
        sku_all_dict  = dict(zip(unique_only(prep_sku(sku_map, "ASI_CRM_Mapping_Cust_Code__c"))["key"],   unique_only(prep_sku(sku_map, "ASI_CRM_Mapping_Cust_Code__c"))["val"]))

        # ---------- 6) Apply mapping
        # Leave CustomerCode BLANK when unmapped (per your requirement)
        # ----------
        jde_from_filtered = (df_rec["CustomerCode_norm"] + '|30020216').map(cust_f_dict)
        jde_from_global   = df_rec["CustomerCode_norm"].map(cust_all_dict)
        df_rec["CustomerCode_final"] = jde_from_filtered.combine_first(jde_from_global).fillna("")

        prt_from_filtered = (df_rec["ProductCode_norm"] + '|30020216').map(sku_f_dict)
        prt_from_global   = df_rec["ProductCode_norm"].map(sku_all_dict)
        df_rec["PRT_Product_Code"] = prt_from_filtered.fillna(prt_from_global)  # may stay NaN

        # ---------- 7) Build output ----------
        df_final = pd.DataFrame({
            "Type": "INV",
            "Action": "U",
            "GroupCode": "30020216",
            "GroupName": "久悅貿易",
            "CustomerCode": df_rec["CustomerCode_final"],          # blank if unmapped
            "CustomerName": df_rec["CustomerName"],
            "Date": df_rec["Date"],
            "PRT_Product_Code": df_rec["PRT_Product_Code"],
            "ProductCode": df_rec["ProductCode_norm"],
            "ProductName": df_rec["ProductName"],
            "Quantity": df_rec["Quantity"].astype(int),
            "DocumentNo": df_rec["DocumentNo"],                    # helper (not exported)
            "_custKey": df_rec["CustomerCode_final"].mask(
                df_rec["CustomerCode_final"].eq(""), df_rec["CustomerCode_norm"]
            ),  # use external code only for de-dup key
        })

        # ---------- 8) De-dup: keep distinct lines (uses doc no + product name + custKey) ----------
        dedup_keys = ["GroupCode","_custKey","Date","ProductCode","ProductName","Quantity","DocumentNo"]
        df_final = safe_drop_duplicates(df_final, dedup_keys)

        # drop helper columns from export
        df_export = df_final.drop(columns=["DocumentNo","_custKey"])

        # ---------- 9) Preview + Export (no headers / no index) ----------
        st.write("✅ Processed Data Preview:")
        show_mapping_preview(df_export)

        output_filename = "30020216 transformation.xlsx"
        df_export.to_excel(output_filename, index=False, header=False)
        with open(output_filename, "rb") as f:
            st.download_button(label="📥 Download Processed File", data=f, file_name=output_filename)
            
elif transformation_choice == "30030061 合歡 OFF":
    import re
    import pandas as pd
    import streamlit as st

    # ============================================================
    # Uploaders
    # ============================================================

    raw_data_file = st.file_uploader(
        "Upload Raw Sales Data (.xlsx)",
        type=["xlsx"],
        key="hehuan_off_raw"
    )

    mapping_file = st.file_uploader(
        "Upload Mapping File (.xlsx)",
        type=["xlsx"],
        key="hehuan_off_mapping"
    )


    if raw_data_file is not None and mapping_file is not None:

        # ========================================================
        # Helpers
        # ========================================================

        def minguo_to_yyyymmdd(value):

            if pd.isna(value):
                return None

            s = str(value).strip()

            match = re.fullmatch(
                r"(\d{2,4})/(\d{1,2})/(\d{1,2})",
                s
            )

            if match:

                year = int(
                    match.group(1)
                )

                month = int(
                    match.group(2)
                )

                day = int(
                    match.group(3)
                )

                if year < 1911:
                    year += 1911

                try:

                    return pd.Timestamp(
                        year=year,
                        month=month,
                        day=day
                    ).strftime(
                        "%Y%m%d"
                    )

                except Exception:
                    return None


            try:

                dt = pd.to_datetime(
                    s,
                    errors="coerce"
                )

                if pd.notna(dt):

                    return dt.strftime(
                        "%Y%m%d"
                    )

            except Exception:
                pass

            return None


        def clean_name(value):

            if pd.isna(value):
                return ""

            s = str(value).strip()

            s = re.sub(
                r"^[\[\【]\s*",
                "",
                s
            )

            s = re.sub(
                r"\s*[\]\】]$",
                "",
                s
            )

            return s.strip()


        def norm_cust(value):

            s = (
                str(value)
                .strip()
                .upper()
                .replace(" ", "")
            )

            return re.sub(
                r"\.0$",
                "",
                s
            )


        def norm_sku(value):

            return (
                str(value)
                .strip()
                .upper()
            )


        # ========================================================
        # Summary / subtotal detector
        # ========================================================

        TOTAL_KEYWORDS = [
            "小計",
            "合計",
            "總計",
            "台幣合計",
            "本頁合計",
            "累計",
            "數量合計",
            "金額合計",
            "總金額",
            "TOTAL",
            "SUBTOTAL",
            "GRAND TOTAL"
        ]


        def is_total_row(*values):

            row_text = " ".join(
                str(v).strip().upper()
                for v in values
                if pd.notna(v)
            )

            row_text = (
                row_text
                .replace("\u3000", "")
                .replace("\xa0", "")
                .replace(" ", "")
            )

            return any(
                keyword
                .upper()
                .replace(" ", "")
                in row_text
                for keyword in TOTAL_KEYWORDS
            )


        # ========================================================
        # 1) Load first sheet
        # ========================================================

        xls = pd.ExcelFile(
            raw_data_file
        )

        sheet = (
            xls.sheet_names[0]
        )


        df = pd.read_excel(
            raw_data_file,
            sheet_name=sheet,
            header=None
        )


        # ========================================================
        # 2) Parse product blocks
        # ========================================================

        records = []

        current_prod_code = None
        current_prod_name = None
        current_date = None
        current_doc = None


        for i in range(
            len(df)
        ):

            c0 = (
                df.iat[i, 0]
                if df.shape[1] > 0
                else None
            )

            c1 = (
                df.iat[i, 1]
                if df.shape[1] > 1
                else None
            )

            c2 = (
                df.iat[i, 2]
                if df.shape[1] > 2
                else None
            )

            c3 = (
                df.iat[i, 3]
                if df.shape[1] > 3
                else None
            )

            c5 = (
                df.iat[i, 5]
                if df.shape[1] > 5
                else None
            )


            c0_text = (
                str(c0).strip()
                if pd.notna(c0)
                else ""
            )


            # ----------------------------------------------------
            # Product header
            # ----------------------------------------------------

            if (
                c0_text
                .startswith(
                    "產品編號"
                )
            ):

                current_prod_code = (
                    norm_sku(c1)
                    if pd.notna(c1)
                    else ""
                )

                current_prod_name = (
                    clean_name(c3)
                )

                continue


            # ----------------------------------------------------
            # IMPORTANT:
            # Skip subtotal / total / footer rows
            # Check multiple columns, not only c2
            # ----------------------------------------------------

            if is_total_row(
                c0,
                c1,
                c2,
                c3
            ):
                continue


            # ----------------------------------------------------
            # Date forward-fill
            # ----------------------------------------------------

            if re.fullmatch(
                r"\d{2,3}/\d{1,2}/\d{1,2}",
                c0_text
            ):

                current_date = (
                    minguo_to_yyyymmdd(
                        c0_text
                    )
                )


            # ----------------------------------------------------
            # Document number forward-fill
            # ----------------------------------------------------

            if (
                isinstance(c1, str)
                and c1.strip()
            ):

                current_doc = (
                    c1.strip()
                )


            # ----------------------------------------------------
            # Quantity
            # ----------------------------------------------------

            qty = pd.to_numeric(
                c5,
                errors="coerce"
            )


            if pd.isna(qty):
                continue


            if qty == 0:
                continue


            # ----------------------------------------------------
            # Need product / date context
            # ----------------------------------------------------

            if not current_prod_code:
                continue

            if not current_date:
                continue


            # ----------------------------------------------------
            # Customer
            # ----------------------------------------------------

            customer_code = (
                str(c2).strip()
                if pd.notna(c2)
                else ""
            )

            customer_name = (
                str(c3).strip()
                if pd.notna(c3)
                else ""
            )


            # Prevent totals/footer rows with numeric values
            if (
                not customer_code
                and not customer_name
            ):
                continue


            if is_total_row(
                customer_code,
                customer_name
            ):
                continue


            records.append({

                "Date":
                    current_date,

                "DocumentNo":
                    current_doc,

                "CustomerCode_ext":
                    customer_code,

                "CustomerName":
                    customer_name,

                "ProductCode":
                    current_prod_code,

                "ProductName":
                    current_prod_name,

                "Quantity":
                    int(float(qty))
            })


        # ========================================================
        # Validate parsed data
        # ========================================================

        if not records:

            st.warning(
                "No valid rows found."
            )

            st.stop()


        df_txn = pd.DataFrame(
            records
        )


        # ========================================================
        # Combine sales + free
        # ========================================================

        group_keys = [
            "Date",
            "DocumentNo",
            "CustomerCode_ext",
            "CustomerName",
            "ProductCode",
            "ProductName"
        ]


        df_txn = safe_groupby_sum(
            df_txn,
            group_keys,
            "Quantity"
        )


        # ========================================================
        # 3) Mappings
        # ========================================================

        cust_map = pd.read_excel(
            mapping_file,
            sheet_name="Customer Mapping",
            dtype=str
        )


        sku_map = pd.read_excel(
            mapping_file,
            sheet_name="SKU Mapping",
            dtype=str
        )


        cust_f = cust_map[
            cust_map[
                "ASI_CRM_Mapping_Cust_No__c"
            ]
            .astype(str)
            .str.replace(
                r"\.0$",
                "",
                regex=True
            )
            == "30030061"
        ].copy()


        sku_f = sku_map[
            sku_map[
                "ASI_CRM_Mapping_Cust_Code__c"
            ]
            .astype(str)
            .str.replace(
                r"\.0$",
                "",
                regex=True
            )
            == "30030061"
        ].copy()


        def prep_cust(
            dfm
        ):

            out = dfm.copy()

            out["key"] = (
                out[
                    "ASI_CRM_Offtake_Customer_No__c"
                ]
                .astype(str)
                .str.strip()
                .str.upper()
                .str.replace(
                    r"\.0$",
                    "",
                    regex=True
                )
                .str.replace(
                    " ",
                    "",
                    regex=False
                )
            )

            out["val"] = (
                out[
                    "ASI_CRM_JDE_Cust_No_Formula__c"
                ]
                .astype(str)
                .str.strip()
            )

            return out[
                [
                    "key",
                    "val"
                ]
            ]


        def prep_sku(
            dfm
        ):

            out = dfm.copy()

            out["key"] = (
                out[
                    "ASI_CRM_Offtake_Product__c"
                ]
                .astype(str)
                .str.strip()
                .str.upper()
            )

            out["val"] = (
                out[
                    "ASI_CRM_SKU_Code__c"
                ]
                .astype(str)
                .str.strip()
            )

            return out[
                [
                    "key",
                    "val"
                ]
            ]


        def unique_only(
            kv
        ):

            g = (
                kv
                .groupby("key")["val"]
                .nunique()
                .reset_index(
                    name="n"
                )
            )

            uniq = (
                g[
                    g["n"] == 1
                ]["key"]
            )

            return (
                kv[
                    kv["key"]
                    .isin(
                        uniq
                    )
                ]
                .drop_duplicates(
                    subset=["key"],
                    keep="first"
                )
            )


        cust_f_clean = unique_only(
            prep_cust(
                cust_f
            )
        )

        cust_all_clean = unique_only(
            prep_cust(
                cust_map
            )
        )

        sku_f_clean = unique_only(
            prep_sku(
                sku_f
            )
        )

        sku_all_clean = unique_only(
            prep_sku(
                sku_map
            )
        )


        cust_f_dict = dict(
            zip(
                cust_f_clean["key"],
                cust_f_clean["val"]
            )
        )

        cust_all_dict = dict(
            zip(
                cust_all_clean["key"],
                cust_all_clean["val"]
            )
        )

        sku_f_dict = dict(
            zip(
                sku_f_clean["key"],
                sku_f_clean["val"]
            )
        )

        sku_all_dict = dict(
            zip(
                sku_all_clean["key"],
                sku_all_clean["val"]
            )
        )


        # ========================================================
        # Normalize + map
        # ========================================================

        df_txn[
            "CustomerCode_norm"
        ] = (
            df_txn[
                "CustomerCode_ext"
            ]
            .apply(
                norm_cust
            )
        )


        df_txn[
            "ProductCode_norm"
        ] = (
            df_txn[
                "ProductCode"
            ]
            .apply(
                norm_sku
            )
        )


        jde_from_filtered = (
            df_txn[
                "CustomerCode_norm"
            ]
            .map(
                cust_f_dict
            )
        )


        jde_from_global = (
            df_txn[
                "CustomerCode_norm"
            ]
            .map(
                cust_all_dict
            )
        )


        df_txn[
            "CustomerCode_final"
        ] = (
            jde_from_filtered
            .combine_first(
                jde_from_global
            )
            .fillna("")
        )


        prt_from_filtered = (
            df_txn[
                "ProductCode_norm"
            ]
            .map(
                sku_f_dict
            )
        )


        prt_from_global = (
            df_txn[
                "ProductCode_norm"
            ]
            .map(
                sku_all_dict
            )
        )


        df_txn[
            "PRT_Product_Code"
        ] = (
            prt_from_filtered
            .combine_first(
                prt_from_global
            )
        )


        # ========================================================
        # 4) Final
        # ========================================================

        df_final = pd.DataFrame({

            "Type":
                "INV",

            "Action":
                "U",

            "GroupCode":
                "30030061",

            "GroupName":
                "合歡 OFF",

            "CustomerCode":
                df_txn[
                    "CustomerCode_final"
                ],

            "CustomerName":
                df_txn[
                    "CustomerName"
                ],

            "Date":
                df_txn[
                    "Date"
                ],

            "PRT_Product_Code":
                df_txn[
                    "PRT_Product_Code"
                ],

            "ProductCode":
                df_txn[
                    "ProductCode_norm"
                ],

            "ProductName":
                df_txn[
                    "ProductName"
                ],

            "Quantity":
                df_txn[
                    "Quantity"
                ].astype(int),

            "DocumentNo":
                df_txn[
                    "DocumentNo"
                ]
        })


        # ========================================================
        # Safe de-duplication
        # ========================================================

        dedup_keys = [
            "DocumentNo",
            "CustomerCode",
            "Date",
            "ProductCode",
            "ProductName",
            "Quantity"
        ]


        df_final = (
            safe_drop_duplicates(
                df_final,
                dedup_keys
            )
        )


        # ========================================================
        # Preview
        # ========================================================

        st.write(
            "✅ Processed Data Preview:"
        )

        show_mapping_preview(
            df_final
        )


        # ========================================================
        # Export
        # ========================================================

        export_cols = [
            "Type",
            "Action",
            "GroupCode",
            "GroupName",
            "CustomerCode",
            "CustomerName",
            "Date",
            "PRT_Product_Code",
            "ProductCode",
            "ProductName",
            "Quantity"
        ]


        output_filename = (
            "30030061_合歡OFF_transformation.xlsx"
        )


        df_final[
            export_cols
        ].to_excel(
            output_filename,
            index=False,
            header=False
        )


        with open(
            output_filename,
            "rb"
        ) as f:

            st.download_button(
                label="📥 Download Processed File",
                data=f,
                file_name=output_filename
            )

elif transformation_choice == "30030076 裕陞（分月）":
    import re
    import pandas as pd
    import streamlit as st

    raw_data_file = st.file_uploader("Upload Raw Sales Data (.xlsx)", type=["xlsx"], key="yusheng_raw_v4")
    mapping_file  = st.file_uploader("Upload Mapping File (.xlsx)", type=["xlsx"], key="yusheng_map_v4")

    if raw_data_file is not None and mapping_file is not None:
        # ---------- Helpers ----------
        def norm_cust(s: str) -> str:
            s = str(s).strip().upper().replace(" ", "")
            return re.sub(r"\.0$", "", s)

        def norm_sku(s: str) -> str:
            return str(s).strip().upper()

        # ---------- 1) Parse ALL sheets (multi product blocks per sheet) ----------
        xls = pd.ExcelFile(raw_data_file)
        sheets = xls.sheet_names

        def extract_sheet(sheet_name: str) -> pd.DataFrame:
            df = pd.read_excel(raw_data_file, sheet_name=sheet_name, header=None)
            if df.empty:
                return pd.DataFrame()

            rows = []
            current_prod_code, current_prod_name = "", ""
            in_table = False  # inside 日期/銷貨單號/客戶編號/客戶簡稱 grid

            def sval(r, c):
                return str(df.iat[r, c]).strip() if (df.shape[1] > c and pd.notna(df.iat[r, c])) else ""

            for r in range(len(df)):
                s0, s1, s2, s3 = sval(r, 0), sval(r, 1), sval(r, 2), sval(r, 3)

                # ---- Product header (two layouts)
                m_inline = re.match(r"^\s*(\d{6,})\s+(.+)$", s0)  # "123456 品名" in col A
                if (re.fullmatch(r"\d{6,}", s0) and s1 and ":" not in s0 and "/" not in s0) or m_inline:
                    if m_inline:
                        current_prod_code, current_prod_name = m_inline.group(1).strip(), m_inline.group(2).strip()
                    else:
                        current_prod_code, current_prod_name = s0, s1
                    in_table = False
                    continue

                # ---- Grid header
                if s0 == "日期" and s1 == "銷貨單號" and s2 == "客戶編號" and s3 == "客戶簡稱":
                    in_table = True
                    continue

                if not in_table or not current_prod_code:
                    continue

                # ---- Footer/summary lines to skip
                if any(k in s0 for k in ["合計", "小計"]):
                    continue

                # ---- Detail line
                # A: 日期  B: 銷貨單號  C: 客戶編號  D: 客戶簡稱  E: 數量
                date_cell = df.iat[r, 0] if df.shape[1] > 0 else None
                qty_cell  = df.iat[r, 4] if df.shape[1] > 4 else None

                # Some workbooks have "列印日期" at the top; DO NOT break on it—just ignore non-date cells
                try:
                    date_fmt = pd.to_datetime(date_cell).strftime("%Y%m%d")
                except Exception:
                    date_fmt = None

                qty = pd.to_numeric(qty_cell, errors="coerce")

                if date_fmt and pd.notna(qty) and float(qty) != 0:
                    rows.append({
                        "Date": date_fmt,
                        "DocumentNo": sval(r, 1),
                        "CustomerCode_ext": sval(r, 2),
                        "CustomerName": sval(r, 3),
                        "ProductCode": norm_sku(current_prod_code),
                        "ProductName": current_prod_name,
                        "Quantity": int(float(qty)),
                    })

            return pd.DataFrame(rows)

        parsed = [extract_sheet(s) for s in sheets]
        df_all = pd.concat([d for d in parsed if not d.empty], ignore_index=True)
        if df_all.empty:
            st.warning("No valid rows found across sheets.")
            st.stop()

        # Combine duplicates within same doc/customer/product/date (e.g., sales + free lines)
        group_keys = ["Date","DocumentNo","CustomerCode_ext","CustomerName","ProductCode","ProductName"]
        df_all = safe_groupby_sum(df_all, group_keys, "Quantity")

        # ---------- 2) Mappings (unique-only; prefer filtered to 30030076, then global) ----------
        cust_map = pd.read_excel(mapping_file, sheet_name="Customer Mapping", dtype=str)
        sku_map  = pd.read_excel(mapping_file, sheet_name="SKU Mapping", dtype=str)

        cust_f = cust_map[cust_map["ASI_CRM_Mapping_Cust_No__c"].astype(str).str.replace(r"\.0$", "", regex=True) == "30030076"].copy()
        sku_f  = sku_map[ sku_map["ASI_CRM_Mapping_Cust_Code__c"].astype(str).str.replace(r"\.0$", "", regex=True) == "30030076"].copy()

        def prep_cust(dfm):
            out = dfm.copy()
            out["key"] = (out["ASI_CRM_Offtake_Customer_No__c"].astype(str)
                          .str.strip().str.upper().str.replace(r"\.0$", "", regex=True)
                          .str.replace(" ", "", regex=False))
            out["val"] = out["ASI_CRM_JDE_Cust_No_Formula__c"].astype(str).str.strip()
            return out[["key","val"]]

        def prep_sku(dfm):
            out = dfm.copy()
            out["key"] = out["ASI_CRM_Offtake_Product__c"].astype(str).str.strip().str.upper()
            out["val"] = out["ASI_CRM_SKU_Code__c"].astype(str).str.strip()
            return out[["key","val"]]

        def unique_only(kv: pd.DataFrame) -> pd.DataFrame:
            g = kv.groupby("key")["val"].nunique().reset_index(name="n")
            uniq = g[g["n"] == 1]["key"]
            return kv[kv["key"].isin(uniq)].drop_duplicates(subset=["key"], keep="first")

        cust_f_dict   = dict(zip(unique_only(prep_cust(cust_f))["key"],   unique_only(prep_cust(cust_f))["val"]))
        cust_all_dict = dict(zip(unique_only(prep_cust(cust_map))["key"], unique_only(prep_cust(cust_map))["val"]))
        sku_f_dict    = dict(zip(unique_only(prep_sku(sku_f))["key"],     unique_only(prep_sku(sku_f))["val"]))
        sku_all_dict  = dict(zip(unique_only(prep_sku(sku_map))["key"],   unique_only(prep_sku(sku_map))["val"]))

        df_all["CustomerCode_norm"] = df_all["CustomerCode_ext"].apply(norm_cust)
        df_all["ProductCode_norm"]  = df_all["ProductCode"].apply(norm_sku)

        jde_filtered = df_all["CustomerCode_norm"].map(cust_f_dict)
        jde_global   = df_all["CustomerCode_norm"].map(cust_all_dict)
        # Per rule: leave blank if unmapped (do NOT keep external)
        df_all["CustomerCode_final"] = jde_filtered.combine_first(jde_global).fillna("")

        prt_filtered = df_all["ProductCode_norm"].map(sku_f_dict)
        prt_global   = df_all["ProductCode_norm"].map(sku_all_dict)
        df_all["PRT_Product_Code"]   = prt_filtered.fillna(prt_global)

        # ---------- 3) Assemble output + Month key ----------
        df_all["Month"] = df_all["Date"].astype(str).str[:6]
        df_final = pd.DataFrame({
            "Type": "INV",
            "Action": "U",
            "GroupCode": "30030076",
            "GroupName": "裕陞",
            "CustomerCode": df_all["CustomerCode_final"],
            "CustomerName": df_all["CustomerName"],
            "Date": df_all["Date"],
            "PRT_Product_Code": df_all["PRT_Product_Code"],
            "ProductCode": df_all["ProductCode_norm"],
            "ProductName": df_all["ProductName"],
            "Quantity": df_all["Quantity"].astype(int),
            "DocumentNo": df_all["DocumentNo"],
            "Month": df_all["Month"],
        })

        # De-dup (conservative: keep DocumentNo)
        dedup_keys = ["DocumentNo","CustomerCode","Date","ProductCode","ProductName","Quantity"]
        df_final = safe_drop_duplicates(df_final, dedup_keys)

        # ---------- 4) Multi-month selector + export ----------
        months = sorted(df_final["Month"].dropna().astype(str).unique().tolist())
        selected_months = st.multiselect("📅 Select month(s) to view/export:", options=months, default=months)

        df_view = df_final[df_final["Month"].isin(selected_months)].copy() if selected_months else df_final.head(0).copy()

        # Drop helper Month; keep DocumentNo for safety
        df_view = df_view[[
            "Type","Action","GroupCode","GroupName",
            "CustomerCode","CustomerName","Date",
            "PRT_Product_Code","ProductCode","ProductName","Quantity","DocumentNo"
        ]]

        st.write("✅ Processed Data Preview:")
        show_mapping_preview(df_view)

        # Filename
        if not selected_months or len(selected_months) == len(months):
            tag = "all_months"
        elif len(selected_months) <= 4:
            tag = "_".join(selected_months)
        else:
            tag = f"{selected_months[0]}_to_{selected_months[-1]}_{len(selected_months)}mo"

        out_name = f"30030076_裕陞_{tag}.xlsx"
        df_view.to_excel(out_name, index=False, header=False)
        with open(out_name, "rb") as f:
            st.download_button("📥 Download Selected Month(s)", f, file_name=out_name)

elif transformation_choice == "30010008 利多吉":
    import re
    import pandas as pd
    import streamlit as st

    # ---- Uploaders: allow both .xls and .xlsx
    raw_data_file = st.file_uploader("Upload Raw Sales Data (.xls/.xlsx)", type=["xls","xlsx"], key="liduoji_raw")
    mapping_file  = st.file_uploader("Upload Mapping File (.xls/.xlsx)",  type=["xls","xlsx"], key="liduoji_map")

    if raw_data_file is not None and mapping_file is not None:
        # =============== engines (.xls needs xlrd) ===============
        def pick_engine(uploaded):
            return "xlrd" if uploaded and uploaded.name.lower().endswith(".xls") else None
        raw_eng = pick_engine(raw_data_file)
        map_eng = pick_engine(mapping_file)

        # =============== helpers ===============
        def minguo_to_ymd(s):
            """114/07/31 -> 20250731; return None if not a date."""
            if s is None or (isinstance(s, float) and pd.isna(s)):
                return None
            s = str(s).strip()
            m = re.match(r"^(\d{3})/(\d{2})/(\d{2})$", s)
            if m:
                y = int(m.group(1)) + 1911
                mth = int(m.group(2))
                d = int(m.group(3))
                return f"{y:04d}{mth:02d}{d:02d}"
            # fallback: try normal datetime
            try:
                return pd.to_datetime(s).strftime("%Y%m%d")
            except Exception:
                return None

        def norm_code(s: str) -> str:
            return str(s).strip().upper().replace(" ", "").replace(".0", "")

        def unique_only_map(df, key_col, val_col, norm=lambda x: x, group_col=None):
            """Build key->val map taking the first value for each key."""
            if group_col:
                # Check if group_col is a column name or a literal value
                if group_col in df.columns:
                    tmp = df[[key_col, val_col, group_col]].dropna().copy()
                    tmp["key"] = tmp[key_col].astype(str).map(norm) + '|' + tmp[group_col].astype(str)
                else:
                    tmp = df[[key_col, val_col]].dropna().copy()
                    tmp["key"] = tmp[key_col].astype(str).map(norm) + '|' + str(group_col)
            else:
                tmp = df[[key_col, val_col]].dropna().copy()
                tmp["key"] = tmp[key_col].astype(str).map(norm)
            tmp["val"] = tmp[val_col].astype(str).str.strip()
            tmp = tmp.drop_duplicates(subset="key", keep="first")
            return dict(zip(tmp["key"], tmp["val"]))

        # ---- header detection helpers (robust to slight shifts)
        def looks_like_header(cells):
            row = [str(c).strip() for c in cells]
            joined = "|".join(row)
            has_date = any(tok in joined for tok in ["銷貨日期", "日期"])
            has_doc  = any(tok in joined for tok in ["銷貨單號", "單據號碼"])
            has_cust = any(tok in joined for tok in ["客戶", "客戶簡稱", "客戶編號", "客戶代號"])
            has_qty  = any(tok in joined for tok in ["數量", "數量(瓶)"])
            return has_date and has_doc and has_cust and has_qty

        def find_indices(header_cells):
            """Return (date_idx, doc_idx, cust_code_idx, cust_name_idx, qty_idx) best-effort."""
            row = [str(c).strip() for c in header_cells]
            def idx_of(cands):
                for t in cands:
                    if t in row:
                        return row.index(t)
                return None
            date_idx = idx_of(["銷貨日期","日期"])
            doc_idx  = idx_of(["銷貨單號","單據號碼"])
            cust_code_idx = idx_of(["客戶編號","客戶代號"])
            cust_name_idx = idx_of(["客戶簡稱","客戶"])
            qty_idx  = idx_of(["數量","數量(瓶)"])
            # fallbacks (common layout: A,B,D,E,F)
            if date_idx is None: date_idx = 0
            if doc_idx  is None: doc_idx  = 1
            if cust_code_idx is None: cust_code_idx = 3
            if cust_name_idx is None: cust_name_idx = 4
            if qty_idx  is None: qty_idx  = 5
            return date_idx, doc_idx, cust_code_idx, cust_name_idx, qty_idx

        # =============== 1) Parse all sheets (blocks: 起訖品號 …) ===============
        xls = pd.ExcelFile(raw_data_file, engine=raw_eng)
        sheets = xls.sheet_names

        def extract_sheet(sheet_name: str) -> pd.DataFrame:
            df = pd.read_excel(raw_data_file, sheet_name=sheet_name, header=None, engine=raw_eng)
            if df.empty:
                return pd.DataFrame()

            ncols = df.shape[1]
            recs = []
            current_code = ""
            current_name = ""
            in_grid = False
            header_idx_tuple = None  # indices for columns within the grid

            def sval(r, c):
                return str(df.iat[r, c]).strip() if (c < ncols and pd.notna(df.iat[r, c])) else ""

            def seek_name_forward(start_row: int) -> str:
                for rr in range(start_row + 1, min(start_row + 4, len(df))):
                    s3 = sval(rr, 3)
                    if s3:
                        return s3
                return ""

            for r in range(len(df)):
                # collect a window of cells for header sniffing when needed
                row_cells = [df.iat[r, c] if (c < ncols and pd.notna(df.iat[r, c])) else "" for c in range(min(12, ncols))]
                s0 = sval(r, 0)

                # ---- product header: "起訖品號：<code>" (name usually in col D)
                if isinstance(s0, str) and s0.startswith("起訖品號："):
                    current_code = s0.replace("起訖品號：", "").strip().upper()
                    # prefer same-row col D; else look forwards
                    maybe_name = sval(r, 3)
                    current_name = maybe_name if maybe_name else seek_name_forward(r)
                    in_grid = False
                    header_idx_tuple = None
                    continue

                # ---- detail grid header (robust detection)
                if looks_like_header(row_cells):
                    in_grid = True
                    header_idx_tuple = find_indices([str(x).strip() for x in row_cells])
                    continue

                if not in_grid or not current_code or header_idx_tuple is None:
                    continue

                # ---- subtotal/other non-data lines: skip (do NOT break the sheet scan)
                joined = "|".join([str(c).strip() for c in row_cells])
                if any(tag in joined for tag in ("合計", "小計")):
                    continue

                # ---- detail row using detected indices
                date_idx, doc_idx, cust_code_idx, cust_name_idx, qty_idx = header_idx_tuple
                date_cell = df.iat[r, date_idx] if date_idx < ncols else None
                doc_cell  = sval(r, doc_idx) if doc_idx < ncols else ""
                cc_cell   = sval(r, cust_code_idx) if cust_code_idx < ncols else ""
                cname_cell= sval(r, cust_name_idx) if cust_name_idx < ncols else ""

                date_ymd  = minguo_to_ymd(date_cell)
                if not date_ymd:
                    # not a detail row (blank, text, footer, next product header, etc.)
                    continue

                # quantity: first try qty_idx; else scan a few cols to the right of name
                qty_val = None
                if qty_idx < ncols:
                    qty_val = pd.to_numeric(df.iat[r, qty_idx], errors="coerce")
                if (qty_val is None) or pd.isna(qty_val):
                    for c in range(min(ncols, cust_name_idx + 1), min(ncols, cust_name_idx + 4)):
                        qv = pd.to_numeric(df.iat[r, c], errors="coerce")
                        if pd.notna(qv):
                            qty_val = qv
                            break

                if qty_val is None or float(qty_val) == 0:
                    continue

                recs.append({
                    "Sheet": sheet_name,
                    "Row": r,
                    "Date": date_ymd,
                    "DocumentNo": doc_cell,
                    "CustomerCode_ext": cc_cell,
                    "CustomerName": cname_cell,
                    "ProductCode": current_code,
                    "ProductName": current_name,
                    "Quantity": int(float(qty_val)),
                })

            return pd.DataFrame(recs)

        # --- Parse all sheets with logging, guard against empty concat
        frames = []
        parse_log = []
        for s in sheets:
            try:
                d = extract_sheet(s)
                n = 0 if d is None else len(d)
                if n:
                    frames.append(d)
                parse_log.append(f"{s}: {n} rows")
            except Exception as e:
                parse_log.append(f"{s}: ERROR → {e}")

        if not frames:
            st.error("No valid rows found in any sheet.\n\nParse summary:\n" + "\n".join(parse_log))
            st.stop()

        df_all = pd.concat(frames, ignore_index=True)

        # Combine duplicates within the same doc/customer/product/date
        group_keys = ["Date", "DocumentNo", "CustomerCode_ext", "CustomerName", "ProductCode", "ProductName"]
        df_all = safe_groupby_sum(df_all, group_keys, "Quantity")

        # =============== 2) Mappings using Composite Keys ===============
        cust_map = pd.read_excel(mapping_file, sheet_name="Customer Mapping", dtype=str, engine=map_eng)
        sku_map  = pd.read_excel(mapping_file, sheet_name="SKU Mapping", dtype=str, engine=map_eng)

        # Customer mapping
        cust_map["ASI_CRM_Mapping_Cust_No__c"] = normalize_key(cust_map["ASI_CRM_Mapping_Cust_No__c"])
        df_customer_mapping = cust_map[normalize_key(cust_map["ASI_CRM_Mapping_Cust_No__c"]) == "30010008"].copy()
        df_customer_mapping['CompositeKey'] = normalize_key(df_customer_mapping['ASI_CRM_Offtake_Customer_No__c']) + '|' + normalize_key(df_customer_mapping['ASI_CRM_Mapping_Cust_No__c'])
        df_customer_mapping = df_customer_mapping.drop_duplicates(subset=['CompositeKey'])

        df_all["CustomerCode_norm"] = df_all["CustomerCode_ext"].map(norm_code)
        df_all['Cust_CompositeKey'] = normalize_key(df_all['CustomerCode_norm']) + '|' + '30010008'

        df_all = df_all.merge(
            df_customer_mapping[['CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c']],
            left_on='Cust_CompositeKey',
            right_on='CompositeKey',
            how='left'
        )

        df_all["CustomerCode"] = df_all["ASI_CRM_JDE_Cust_No_Formula__c"].fillna("")
        df_all.drop(columns=['Cust_CompositeKey', 'CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c'], inplace=True)

        # SKU mapping
        sku_map["ASI_CRM_Mapping_Cust_Code__c"] = normalize_key(sku_map["ASI_CRM_Mapping_Cust_Code__c"])
        df_sku_mapping = sku_map[normalize_key(sku_map["ASI_CRM_Mapping_Cust_Code__c"]) == "30010008"].copy()
        df_sku_mapping['CompositeKey'] = normalize_key(df_sku_mapping['ASI_CRM_Offtake_Product__c']) + '|' + normalize_key(df_sku_mapping['ASI_CRM_Mapping_Cust_Code__c'])
        df_sku_mapping = df_sku_mapping.drop_duplicates(subset=['CompositeKey'])

        df_all["ProductCode_norm"] = df_all["ProductCode"].str.strip().str.upper()
        df_all['Prod_CompositeKey'] = normalize_key(df_all['ProductCode_norm']) + '|' + '30010008'

        df_all = df_all.merge(
            df_sku_mapping[['CompositeKey', 'ASI_CRM_SKU_Code__c']],
            left_on='Prod_CompositeKey',
            right_on='CompositeKey',
            how='left'
        )

        df_all["PRT_Product_Code"] = df_all["ASI_CRM_SKU_Code__c"]
        df_all.drop(columns=['Prod_CompositeKey', 'CompositeKey', 'ASI_CRM_SKU_Code__c'], inplace=True)

        # =============== 3) Assemble final output (preserve order) ===============
        df_all = df_all.sort_values(["Date", "DocumentNo"]).reset_index(drop=True)

        final = pd.DataFrame({
            "Type": "INV",
            "Action": "U",
            "GroupCode": "30010008",
            "GroupName": "利多吉",
            "CustomerCode": df_all["CustomerCode"],
            "CustomerName": df_all["CustomerName"],
            "Date": df_all["Date"],
            "PRT_Product_Code": df_all["PRT_Product_Code"],
            "ProductCode": df_all["ProductCode_norm"],
            "ProductName": df_all["ProductName"],
            "Quantity": df_all["Quantity"].astype(int),
            "DocumentNo": df_all["DocumentNo"],
        })

        # ---- UI
        st.write("✅ Processed Data Preview:")
        show_mapping_preview(final, max_rows=30)

        with st.expander("🔎 Parse summary (per sheet)"):
            st.code("\n".join(parse_log))

        # Export (no headers, no index)
        out_name = "30010008_利多吉_transformation.xlsx"
        final.to_excel(out_name, index=False, header=False)
        with open(out_name, "rb") as f:
            st.download_button("📥 Download Processed File", f, file_name=out_name)

elif transformation_choice == "30010154 亨玖":
    import re
    import calendar
    import pandas as pd
    import streamlit as st

    # ---- Uploaders: allow both .xls and .xlsx
    raw_data_file = st.file_uploader("Upload Raw Sales Data (.xls/.xlsx)", type=["xls","xlsx"], key="hengjiu_raw")
    mapping_file  = st.file_uploader("Upload Mapping File (.xls/.xlsx)",  type=["xls","xlsx"], key="hengjiu_map")

    if raw_data_file is not None and mapping_file is not None:
        # -------- Engines (.xls needs xlrd) --------
        def pick_engine(uploaded):
            return "xlrd" if uploaded and uploaded.name.lower().endswith(".xls") else None
        raw_eng = pick_engine(raw_data_file)
        map_eng = pick_engine(mapping_file)

        # -------- Helpers --------
        def find_period_end_ymd(frame: pd.DataFrame) -> str | None:
            """Look for '114.7' style period and return end-of-month YYYYMMDD."""
            max_r = min(len(frame), 20)
            max_c = min(frame.shape[1], 8)
            for r in range(max_r):
                for c in range(max_c):
                    val = frame.iat[r, c]
                    if pd.isna(val):
                        continue
                    s = str(val).strip()
                    m = re.match(r'^(\d{3})\.(\d{1,2})$', s)
                    if m:
                        y = int(m.group(1)) + 1911
                        mth = int(m.group(2))
                        last_day = calendar.monthrange(y, mth)[1]
                        return f"{y:04d}{mth:02d}{last_day:02d}"
            return None

        def unique_only_map(df, key_col, val_col, normalize=lambda s: s, group_col=None):
            """Build key->val map taking the first value for each key."""
            if group_col:
                if group_col in df.columns:
                    tmp = df[[key_col, val_col, group_col]].dropna().copy()
                    tmp["key"] = tmp[key_col].astype(str).map(normalize) + '|' + tmp[group_col].astype(str)
                else:
                    tmp = df[[key_col, val_col]].dropna().copy()
                    tmp["key"] = tmp[key_col].astype(str).map(normalize) + '|' + str(group_col)
            else:
                tmp = df[[key_col, val_col]].dropna().copy()
                tmp["key"] = tmp[key_col].astype(str).map(normalize)
            tmp["val"] = tmp[val_col].astype(str).str.strip()
            tmp = tmp.drop_duplicates(subset="key", keep="first")
            return dict(zip(tmp["key"], tmp["val"]))

        norm_code = lambda s: str(s).strip().upper().replace(" ", "").replace(".0", "")
        norm_sku  = lambda s: str(s).strip().upper()

        # -------- 1) Parse ALL sheets --------
        xls = pd.ExcelFile(raw_data_file, engine=raw_eng)
        sheets = xls.sheet_names

        def extract_sheet(sheet_name: str) -> pd.DataFrame:
            df = pd.read_excel(raw_data_file, sheet_name=sheet_name, header=None, engine=raw_eng)
            if df.empty:
                return pd.DataFrame()

            # find period end date (YYYYMMDD)
            period_date = find_period_end_ymd(df)

            # locate header row (產品編號, 發票品名, 客戶/廠商簡稱, 客戶/廠商編號, 數量)
            header_row = None
            for r in range(len(df)):
                row = [str(df.iat[r, c]).strip() if (c < df.shape[1] and pd.notna(df.iat[r, c])) else "" for c in range(df.shape[1])]
                if ("產品編號" in row and "發票品名" in row and "客戶/廠商編號" in row and "數量" in row):
                    header_row = r
                    break
            if header_row is None:
                return pd.DataFrame()

            recs = []
            current_prod_code = None
            current_prod_name = None

            for r in range(header_row + 1, len(df)):
                prod_code = df.iat[r, 0] if df.shape[1] > 0 else None
                prod_name = df.iat[r, 1] if df.shape[1] > 1 else None
                cust_name = df.iat[r, 2] if df.shape[1] > 2 else None
                cust_code = df.iat[r, 3] if df.shape[1] > 3 else None
                qty_cell  = df.iat[r, 4] if df.shape[1] > 4 else None

                # New product header row
                if isinstance(prod_code, str) and prod_code.strip():
                    current_prod_code = norm_sku(prod_code)
                    current_prod_name = str(prod_name).strip() if isinstance(prod_name, str) else ""
                    # same-row customer?
                    if isinstance(cust_name, str) and cust_name.strip():
                        q = pd.to_numeric(qty_cell, errors="coerce")
                        if pd.notna(q) and q != 0:
                            recs.append({
                                "Date": period_date,
                                "CustomerCode_ext": str(cust_code).strip() if cust_code is not None else "",
                                "CustomerName": cust_name.strip(),
                                "ProductCode": current_prod_code,
                                "ProductName": current_prod_name,
                                "Quantity": int(q),
                            })
                    continue

                # Detail row under current product
                if current_prod_code and isinstance(cust_name, str) and cust_name.strip():
                    q = pd.to_numeric(qty_cell, errors="coerce")
                    if pd.notna(q) and q != 0:
                        recs.append({
                            "Date": period_date,
                            "CustomerCode_ext": str(cust_code).strip() if cust_code is not None else "",
                            "CustomerName": cust_name.strip(),
                            "ProductCode": current_prod_code,
                            "ProductName": current_prod_name,
                            "Quantity": int(q),
                        })

            return pd.DataFrame(recs)

        frames, parse_log = [], []
        for s in sheets:
            try:
                d = extract_sheet(s)
                n = 0 if d is None else len(d)
                if n:
                    frames.append(d)
                parse_log.append(f"{s}: {n} rows")
            except Exception as e:
                parse_log.append(f"{s}: ERROR → {e}")

        if not frames:
            st.error("No valid rows found in any sheet.\n\nParse summary:\n" + "\n".join(parse_log))
            st.stop()

        df_all = pd.concat(frames, ignore_index=True)

        # -------- 2) Mappings (unique-only; prefer filtered 30010154, then global) --------
        cust_map = pd.read_excel(mapping_file, sheet_name="Customer Mapping", dtype=str, engine=map_eng)
        sku_map  = pd.read_excel(mapping_file, sheet_name="SKU Mapping",    dtype=str, engine=map_eng)

        cust_map["ASI_CRM_Mapping_Cust_No__c"] = normalize_key(cust_map["ASI_CRM_Mapping_Cust_No__c"])
        sku_map["ASI_CRM_Mapping_Cust_Code__c"] = normalize_key(sku_map["ASI_CRM_Mapping_Cust_Code__c"])

        cust_f = cust_map[normalize_key(cust_map["ASI_CRM_Mapping_Cust_No__c"]) == "30010154"].copy()
        sku_f  = sku_map[normalize_key(sku_map["ASI_CRM_Mapping_Cust_Code__c"]) == "30010154"].copy()

        cust_f_map = unique_only_map(cust_f,  "ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", norm_code, "ASI_CRM_Mapping_Cust_No__c")
        cust_g_map = unique_only_map(cust_map,"ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", norm_code, "ASI_CRM_Mapping_Cust_No__c")
        sku_f_map  = unique_only_map(sku_f,   "ASI_CRM_Offtake_Product__c",     "ASI_CRM_SKU_Code__c",           norm_sku, "ASI_CRM_Mapping_Cust_Code__c")
        sku_g_map  = unique_only_map(sku_map, "ASI_CRM_Offtake_Product__c",     "ASI_CRM_SKU_Code__c",           norm_sku, "ASI_CRM_Mapping_Cust_Code__c")

        df_all["CustomerCode_norm"] = df_all["CustomerCode_ext"].map(norm_code)
        df_all["Cust_CompositeKey"] = df_all["CustomerCode_norm"] + '|' + '30010154'
        df_all["CustomerCode"] = df_all["Cust_CompositeKey"].map(cust_f_map).fillna(
                                  df_all["Cust_CompositeKey"].map(cust_g_map)).fillna("")  # leave blank if unmapped

        df_all["ProductCode_norm"] = df_all["ProductCode"].map(norm_sku)
        df_all["Prod_CompositeKey"] = df_all["ProductCode_norm"] + '|' + '30010154'
        df_all["PRT_Product_Code"] = df_all["Prod_CompositeKey"].map(sku_f_map).fillna(
                                      df_all["Prod_CompositeKey"].map(sku_g_map)).fillna("")

        # -------- 3) Assemble final + aggregate duplicates --------
        final_fixed = pd.DataFrame({
            "Type": "INV",
            "Action": "U",
            "GroupCode": "30010154",
            "GroupName": "亨玖",
            "CustomerCode": df_all["CustomerCode"],
            "CustomerName": df_all["CustomerName"],
            "Date": df_all["Date"],
            "PRT_Product_Code": df_all["PRT_Product_Code"],
            "ProductCode": df_all["ProductCode_norm"],
            "ProductName": df_all["ProductName"],
            "Quantity": df_all["Quantity"].astype(int),
        })

        final_fixed = protect_unmapped_values(final_fixed)
        final_fixed = final_fixed.groupby(
            ["Type","Action","GroupCode","GroupName",
             "CustomerCode","CustomerName","Date",
             "PRT_Product_Code","ProductCode","ProductName"],
            as_index=False,
            dropna=False
        )["Quantity"].sum()

        # -------- UI --------
        st.write("✅ Processed Data Preview (first 25 rows):")
        show_mapping_preview(final_fixed, max_rows=25)

        with st.expander("🔎 Parse summary (per sheet)"):
            st.code("\n".join(parse_log))

        # Download (no headers, no index)
        out_name = "30010154_亨玖_transformation.xlsx"
        final_fixed.to_excel(out_name, index=False, header=False)
        with open(out_name, "rb") as f:
            st.download_button("📥 Download Processed File", f, file_name=out_name)

elif transformation_choice == "30010185 瑞星翰德(夜點)":

    # ============================================================
    # 0) Imports
    # ============================================================

    import io
    import re

    import pandas as pd
    import streamlit as st


    # ============================================================
    # 1) Basic Settings
    # ============================================================

    GROUP_CODE = "30010185"
    GROUP_NAME = "瑞星翰德(夜點)"

    OUTPUT_FILE_NAME = (
        "30010185_瑞星翰德_夜點_transformation.xlsx"
    )


    # ============================================================
    # 2) File Upload
    # ============================================================

    raw_data_file = st.file_uploader(
        "Upload Raw Sales Data (.xls/.xlsx)",
        type=["xls", "xlsx"],
        key="ruixing_night_raw"
    )

    mapping_file = st.file_uploader(
        "Upload Mapping File (.xls/.xlsx)",
        type=["xls", "xlsx"],
        key="ruixing_night_map"
    )


    # ============================================================
    # 3) Helper Functions
    # ============================================================

    def pick_engine(uploaded_file):
        """
        Select the appropriate Excel engine.

        .xls  -> xlrd
        .xlsx -> pandas default engine
        """

        if (
            uploaded_file is not None
            and uploaded_file.name.lower().endswith(".xls")
        ):
            return "xlrd"

        return None


    def normalize_value(value):
        """
        Normalise one customer/product/mapping key.

        Examples:
        ' R01-33 '   -> 'R01-33'
        '30010185.0' -> '30010185'
        """

        if pd.isna(value):
            return ""

        value = str(value).strip().upper()

        # Remove all spaces
        value = re.sub(r"\s+", "", value)

        # Remove Excel numeric suffix only at the end
        value = re.sub(r"\.0$", "", value)

        return value


    def normalize_series(series):
        """Normalise all values in a pandas Series."""

        return series.map(normalize_value)


    def parse_period_end(df):
        """
        Find the sales period and return the end date as YYYYMMDD.

        Supported formats:
        2026.08.01-2026.08.30
        2026/08/01~2026/08/30
        2026-08-01 至 2026-08-30
        115/08/01~115/08/30
        """

        for row_index in range(min(30, len(df))):

            row_text = " ".join(
                str(df.iat[row_index, column_index]).strip()
                for column_index in range(df.shape[1])
                if pd.notna(
                    df.iat[row_index, column_index]
                )
            )

            # ----------------------------------------------------
            # Western calendar
            # ----------------------------------------------------

            western_match = re.search(
                r"(\d{4})[./-](\d{1,2})[./-](\d{1,2})"
                r"\s*[-~～至]\s*"
                r"(\d{4})[./-](\d{1,2})[./-](\d{1,2})",
                row_text
            )

            if western_match:

                end_year = int(western_match.group(4))
                end_month = int(western_match.group(5))
                end_day = int(western_match.group(6))

                return (
                    f"{end_year:04d}"
                    f"{end_month:02d}"
                    f"{end_day:02d}"
                )

            # ----------------------------------------------------
            # ROC calendar
            # ----------------------------------------------------

            roc_match = re.search(
                r"(\d{3})[./-](\d{1,2})[./-](\d{1,2})"
                r"\s*[-~～至]\s*"
                r"(\d{3})[./-](\d{1,2})[./-](\d{1,2})",
                row_text
            )

            if roc_match:

                end_year = int(roc_match.group(4)) + 1911
                end_month = int(roc_match.group(5))
                end_day = int(roc_match.group(6))

                return (
                    f"{end_year:04d}"
                    f"{end_month:02d}"
                    f"{end_day:02d}"
                )

        return None


    def locate_columns(df):
        """
        Find the header row and identify column positions.

        Required raw-data columns:
        客戶 編號 / 客戶編號
        客戶名稱
        產品
        產品名稱
        數量
        """

        required_headers = {
            "客戶編號",
            "客戶名稱",
            "產品",
            "產品名稱",
            "數量"
        }

        for row_index in range(len(df)):

            normalized_headers = [
                re.sub(
                    r"\s+",
                    "",
                    str(
                        df.iat[row_index, column_index]
                    ).strip()
                )
                if pd.notna(
                    df.iat[row_index, column_index]
                )
                else ""
                for column_index in range(df.shape[1])
            ]

            if required_headers.issubset(
                set(normalized_headers)
            ):

                column_positions = {
                    header: normalized_headers.index(header)
                    for header in required_headers
                }

                return row_index, column_positions

        return None, None


    def extract_sheet(excel_file, sheet_name):
        """
        Extract valid sales rows from one worksheet.
        """

        df = pd.read_excel(
            excel_file,
            sheet_name=sheet_name,
            header=None
        )

        if df.empty:
            return pd.DataFrame(), "empty sheet"

        # --------------------------------------------------------
        # Find period end date
        # --------------------------------------------------------

        date_end = parse_period_end(df)

        if date_end is None:
            return (
                pd.DataFrame(),
                "period end date not found"
            )

        # --------------------------------------------------------
        # Find column positions
        # --------------------------------------------------------

        header_row, columns = locate_columns(df)

        if header_row is None:
            return (
                pd.DataFrame(),
                "required header row not found"
            )

        records = []

        # --------------------------------------------------------
        # Extract sales rows
        # --------------------------------------------------------

        for row_index in range(
            header_row + 1,
            len(df)
        ):

            customer_code = df.iat[
                row_index,
                columns["客戶編號"]
            ]

            customer_name = df.iat[
                row_index,
                columns["客戶名稱"]
            ]

            product_code = df.iat[
                row_index,
                columns["產品"]
            ]

            product_name = df.iat[
                row_index,
                columns["產品名稱"]
            ]

            quantity = df.iat[
                row_index,
                columns["數量"]
            ]

            # Skip total rows and blank rows
            if pd.isna(customer_code):
                continue

            if pd.isna(customer_name):
                continue

            if pd.isna(product_code):
                continue

            if pd.isna(product_name):
                continue

            numeric_quantity = pd.to_numeric(
                quantity,
                errors="coerce"
            )

            if pd.isna(numeric_quantity):
                continue

            if numeric_quantity == 0:
                continue

            records.append({
                "Date": date_end,
                "CustomerCode_ext": normalize_value(
                    customer_code
                ),
                "CustomerName": str(
                    customer_name
                ).strip(),
                "ProductCode": normalize_value(
                    product_code
                ),
                "ProductName": str(
                    product_name
                ).strip(),
                "Quantity": numeric_quantity,
                "Sheet": str(sheet_name)
            })

        extracted_data = pd.DataFrame(records)

        return extracted_data, "ok"


    def validate_mapping_columns(
        dataframe,
        required_columns,
        sheet_name
    ):
        """
        Check whether the required mapping columns exist.
        """

        missing_columns = [
            column
            for column in required_columns
            if column not in dataframe.columns
        ]

        if missing_columns:

            raise ValueError(
                f"Mapping sheet '{sheet_name}' "
                f"is missing columns: "
                + ", ".join(missing_columns)
            )


    # ============================================================
    # 4) Start Processing
    # ============================================================

    if (
        raw_data_file is not None
        and mapping_file is not None
    ):

        try:

            # ====================================================
            # 5) Open Excel Files
            # ====================================================

            raw_engine = pick_engine(
                raw_data_file
            )

            mapping_engine = pick_engine(
                mapping_file
            )

            raw_excel = pd.ExcelFile(
                raw_data_file,
                engine=raw_engine
            )

            mapping_excel = pd.ExcelFile(
                mapping_file,
                engine=mapping_engine
            )


            # ====================================================
            # 6) Read All Raw Data Worksheets
            # ====================================================

            frames = []
            parse_log = []

            for sheet_name in raw_excel.sheet_names:

                try:

                    extracted_data, status = (
                        extract_sheet(
                            raw_excel,
                            sheet_name
                        )
                    )

                    row_count = len(extracted_data)

                    if row_count > 0:
                        frames.append(
                            extracted_data
                        )

                    parse_log.append(
                        f"{sheet_name}: "
                        f"{row_count} rows "
                        f"({status})"
                    )

                except Exception as sheet_error:

                    parse_log.append(
                        f"{sheet_name}: "
                        f"ERROR - {sheet_error}"
                    )

            if not frames:

                st.error(
                    "No valid rows were found "
                    "in any worksheet."
                    "\n\n"
                    + "\n".join(parse_log)
                )

                st.stop()

            df_all = pd.concat(
                frames,
                ignore_index=True
            )

            raw_row_count = len(df_all)


            # ====================================================
            # 7) Customer Mapping
            # ====================================================

            customer_mapping = pd.read_excel(
                mapping_excel,
                sheet_name="Customer Mapping",
                dtype=str
            )

            customer_required_columns = [
                "ASI_CRM_Mapping_Cust_No__c",
                "ASI_CRM_Offtake_Customer_No__c",
                "ASI_CRM_JDE_Cust_No_Formula__c"
            ]

            validate_mapping_columns(
                customer_mapping,
                customer_required_columns,
                "Customer Mapping"
            )

            # ----------------------------------------------------
            # Normalise customer mapping columns
            # ----------------------------------------------------

            customer_mapping[
                "MappingGroup"
            ] = normalize_series(
                customer_mapping[
                    "ASI_CRM_Mapping_Cust_No__c"
                ]
            )

            customer_mapping[
                "ExternalCustomerCode"
            ] = normalize_series(
                customer_mapping[
                    "ASI_CRM_Offtake_Customer_No__c"
                ]
            )

            customer_mapping[
                "MappedCustomerCode"
            ] = normalize_series(
                customer_mapping[
                    "ASI_CRM_JDE_Cust_No_Formula__c"
                ]
            )

            # ----------------------------------------------------
            # Keep only this customer group
            # ----------------------------------------------------

            customer_mapping = customer_mapping[
                customer_mapping[
                    "MappingGroup"
                ] == GROUP_CODE
            ].copy()

            # Remove mapping rows without an external customer code
            customer_mapping = customer_mapping[
                customer_mapping[
                    "ExternalCustomerCode"
                ] != ""
            ].copy()

            # ----------------------------------------------------
            # Create customer composite key
            # ----------------------------------------------------

            customer_mapping[
                "CustomerCompositeKey"
            ] = (
                customer_mapping[
                    "ExternalCustomerCode"
                ]
                + "|"
                + customer_mapping[
                    "MappingGroup"
                ]
            )

            customer_mapping = (
                customer_mapping
                .drop_duplicates(
                    subset=[
                        "CustomerCompositeKey"
                    ],
                    keep="first"
                )
            )

            # ----------------------------------------------------
            # Create raw-data customer composite key
            # ----------------------------------------------------

            df_all[
                "CustomerCode_norm"
            ] = normalize_series(
                df_all[
                    "CustomerCode_ext"
                ]
            )

            df_all[
                "CustomerCompositeKey"
            ] = (
                df_all[
                    "CustomerCode_norm"
                ]
                + "|"
                + GROUP_CODE
            )

            # ----------------------------------------------------
            # Merge customer mapping
            # ----------------------------------------------------

            df_all = df_all.merge(
                customer_mapping[
                    [
                        "CustomerCompositeKey",
                        "MappedCustomerCode"
                    ]
                ],
                on="CustomerCompositeKey",
                how="left",
                validate="many_to_one"
            )

            # Important:
            # Unmapped customer codes must become blank strings,
            # not NaN.
            df_all[
                "CustomerCode"
            ] = (
                df_all[
                    "MappedCustomerCode"
                ]
                .fillna("")
                .astype(str)
                .str.strip()
            )

            df_all.drop(
                columns=[
                    "CustomerCompositeKey",
                    "MappedCustomerCode"
                ],
                inplace=True
            )


            # ====================================================
            # 8) SKU Mapping
            # ====================================================

            sku_mapping = pd.read_excel(
                mapping_excel,
                sheet_name="SKU Mapping",
                dtype=str
            )

            sku_required_columns = [
                "ASI_CRM_Mapping_Cust_Code__c",
                "ASI_CRM_Offtake_Product__c",
                "ASI_CRM_SKU_Code__c"
            ]

            validate_mapping_columns(
                sku_mapping,
                sku_required_columns,
                "SKU Mapping"
            )

            # ----------------------------------------------------
            # Normalise SKU mapping columns
            # ----------------------------------------------------

            sku_mapping[
                "MappingGroup"
            ] = normalize_series(
                sku_mapping[
                    "ASI_CRM_Mapping_Cust_Code__c"
                ]
            )

            sku_mapping[
                "ExternalProductCode"
            ] = normalize_series(
                sku_mapping[
                    "ASI_CRM_Offtake_Product__c"
                ]
            )

            sku_mapping[
                "MappedProductCode"
            ] = normalize_series(
                sku_mapping[
                    "ASI_CRM_SKU_Code__c"
                ]
            )

            # ----------------------------------------------------
            # Keep only this customer group
            # ----------------------------------------------------

            sku_mapping = sku_mapping[
                sku_mapping[
                    "MappingGroup"
                ] == GROUP_CODE
            ].copy()

            # Remove mapping rows without an external product code
            sku_mapping = sku_mapping[
                sku_mapping[
                    "ExternalProductCode"
                ] != ""
            ].copy()

            # ----------------------------------------------------
            # Create SKU composite key
            # ----------------------------------------------------

            sku_mapping[
                "ProductCompositeKey"
            ] = (
                sku_mapping[
                    "ExternalProductCode"
                ]
                + "|"
                + sku_mapping[
                    "MappingGroup"
                ]
            )

            sku_mapping = (
                sku_mapping
                .drop_duplicates(
                    subset=[
                        "ProductCompositeKey"
                    ],
                    keep="first"
                )
            )

            # ----------------------------------------------------
            # Create raw-data product composite key
            # ----------------------------------------------------

            df_all[
                "ProductCode_norm"
            ] = normalize_series(
                df_all[
                    "ProductCode"
                ]
            )

            df_all[
                "ProductCompositeKey"
            ] = (
                df_all[
                    "ProductCode_norm"
                ]
                + "|"
                + GROUP_CODE
            )

            # ----------------------------------------------------
            # Merge SKU mapping
            # ----------------------------------------------------

            df_all = df_all.merge(
                sku_mapping[
                    [
                        "ProductCompositeKey",
                        "MappedProductCode"
                    ]
                ],
                on="ProductCompositeKey",
                how="left",
                validate="many_to_one"
            )

            # Important:
            # Unmapped SKU codes must become blank strings,
            # not NaN.
            df_all[
                "PRT_Product_Code"
            ] = (
                df_all[
                    "MappedProductCode"
                ]
                .fillna("")
                .astype(str)
                .str.strip()
            )

            df_all.drop(
                columns=[
                    "ProductCompositeKey",
                    "MappedProductCode"
                ],
                inplace=True
            )


            # ====================================================
            # 9) Assemble Final Output
            # ====================================================

            final = pd.DataFrame({

                "Type": "INV",

                "Action": "U",

                "GroupCode": GROUP_CODE,

                "GroupName": GROUP_NAME,

                # Mapping result
                "CustomerCode":
                    df_all["CustomerCode"],

                # Original customer information
                "OriginalCustomerCode":
                    df_all["CustomerCode_ext"],

                "CustomerName":
                    df_all["CustomerName"],

                "Date":
                    df_all["Date"],

                # Mapping result
                "PRT_Product_Code":
                    df_all["PRT_Product_Code"],

                # Original product information
                "ProductCode":
                    df_all["ProductCode_norm"],

                "ProductName":
                    df_all["ProductName"],

                "Quantity":
                    df_all["Quantity"],

                "Sheet":
                    df_all["Sheet"]
            })


            # ====================================================
            # 10) Protect Unmapped Rows
            # ====================================================

            text_columns = [
                "Type",
                "Action",
                "GroupCode",
                "GroupName",
                "CustomerCode",
                "OriginalCustomerCode",
                "CustomerName",
                "Date",
                "PRT_Product_Code",
                "ProductCode",
                "ProductName",
                "Sheet"
            ]

            # Convert every grouping column to a non-null string.
            # This prevents groupby from deleting unmapped rows.
            for column in text_columns:

                final[column] = (
                    final[column]
                    .fillna("")
                    .astype(str)
                    .str.strip()
                )

            final["Quantity"] = pd.to_numeric(
                final["Quantity"],
                errors="coerce"
            ).fillna(0)


            # ====================================================
            # 11) Create Safe Duplicate Keys
            # ====================================================

            # ----------------------------------------------------
            # Customer duplicate key
            # ----------------------------------------------------

            # Normally use the mapped CustomerCode.
            final[
                "_CustomerDuplicateKey"
            ] = final["CustomerCode"]

            customer_unmapped_mask = (
                final[
                    "_CustomerDuplicateKey"
                ] == ""
            )

            # If CustomerCode is not mapped,
            # use original code + customer name.
            final.loc[
                customer_unmapped_mask,
                "_CustomerDuplicateKey"
            ] = (
                "UNMAPPED_CUSTOMER|"
                + final.loc[
                    customer_unmapped_mask,
                    "OriginalCustomerCode"
                ]
                + "|"
                + final.loc[
                    customer_unmapped_mask,
                    "CustomerName"
                ]
            )

            # ----------------------------------------------------
            # Product duplicate key
            # ----------------------------------------------------

            # Normally use the mapped PRT product code.
            final[
                "_ProductDuplicateKey"
            ] = final["PRT_Product_Code"]

            product_unmapped_mask = (
                final[
                    "_ProductDuplicateKey"
                ] == ""
            )

            # If SKU is not mapped,
            # use original product code + product name.
            final.loc[
                product_unmapped_mask,
                "_ProductDuplicateKey"
            ] = (
                "UNMAPPED_PRODUCT|"
                + final.loc[
                    product_unmapped_mask,
                    "ProductCode"
                ]
                + "|"
                + final.loc[
                    product_unmapped_mask,
                    "ProductName"
                ]
            )


            # ====================================================
            # 12) Aggregate Duplicate Rows
            # ====================================================

            grouping_columns = [
                "Type",
                "Action",
                "GroupCode",
                "GroupName",

                "_CustomerDuplicateKey",
                "_ProductDuplicateKey",

                "CustomerCode",
                "OriginalCustomerCode",
                "CustomerName",
                "Date",
                "PRT_Product_Code",
                "ProductCode",
                "ProductName",
                "Sheet"
            ]

            final = (
                final
                .groupby(
                    grouping_columns,
                    as_index=False,
                    dropna=False
                )["Quantity"]
                .sum()
            )

            # Remove temporary duplicate keys
            final.drop(
                columns=[
                    "_CustomerDuplicateKey",
                    "_ProductDuplicateKey"
                ],
                inplace=True
            )

            # Sort final output
            final = (
                final
                .sort_values(
                    [
                        "Sheet",
                        "ProductCode",
                        "CustomerName"
                    ]
                )
                .reset_index(drop=True)
            )

            # Convert Quantity to integer
            # when all quantities are whole numbers.
            if (
                final["Quantity"] % 1 == 0
            ).all():

                final["Quantity"] = (
                    final["Quantity"]
                    .astype(int)
                )


            # ====================================================
            # 13) Mapping Status
            # ====================================================

            final["CustomerMappingStatus"] = (
                final["CustomerCode"]
                .ne("")
                .map({
                    True: "Mapped",
                    False: "Unmapped"
                })
            )

            final["SKUMappingStatus"] = (
                final["PRT_Product_Code"]
                .ne("")
                .map({
                    True: "Mapped",
                    False: "Unmapped"
                })
            )

            final["OverallMappingStatus"] = "Fully Mapped"

            customer_only_unmapped = (
                (final["CustomerCode"] == "")
                & (final["PRT_Product_Code"] != "")
            )

            sku_only_unmapped = (
                (final["CustomerCode"] != "")
                & (final["PRT_Product_Code"] == "")
            )

            both_unmapped = (
                (final["CustomerCode"] == "")
                & (final["PRT_Product_Code"] == "")
            )

            final.loc[
                customer_only_unmapped,
                "OverallMappingStatus"
            ] = "Customer Unmapped"

            final.loc[
                sku_only_unmapped,
                "OverallMappingStatus"
            ] = "SKU Unmapped"

            final.loc[
                both_unmapped,
                "OverallMappingStatus"
            ] = "Customer and SKU Unmapped"


            # ====================================================
            # 14) Unmapped DataFrames
            # ====================================================

            unmapped_customers = final[
                final["CustomerCode"] == ""
            ].copy()

            unmapped_skus = final[
                final["PRT_Product_Code"] == ""
            ].copy()

            both_unmapped_records = final[
                (
                    final["CustomerCode"] == ""
                )
                & (
                    final["PRT_Product_Code"] == ""
                )
            ].copy()


            # ====================================================
            # 15) Processing Summary
            # ====================================================

            final_row_count = len(final)

            fully_mapped_count = len(
                final[
                    final[
                        "OverallMappingStatus"
                    ] == "Fully Mapped"
                ]
            )

            customer_unmapped_count = len(
                unmapped_customers
            )

            sku_unmapped_count = len(
                unmapped_skus
            )

            both_unmapped_count = len(
                both_unmapped_records
            )


            # ====================================================
            # 16) Streamlit Preview
            # ====================================================

            st.success(
                "Processing completed successfully."
            )

            summary_col1, summary_col2 = (
                st.columns(2)
            )

            with summary_col1:

                st.metric(
                    "Raw rows",
                    raw_row_count
                )

                st.metric(
                    "Final rows",
                    final_row_count
                )

                st.metric(
                    "Fully mapped rows",
                    fully_mapped_count
                )

            with summary_col2:

                st.metric(
                    "Unmapped customer rows",
                    customer_unmapped_count
                )

                st.metric(
                    "Unmapped SKU rows",
                    sku_unmapped_count
                )

                st.metric(
                    "Customer and SKU both unmapped",
                    both_unmapped_count
                )

            st.write(
                "✅ Processed Data Preview"
            )

            preview_columns = [
                "Type",
                "Action",
                "GroupCode",
                "GroupName",
                "CustomerCode",
                "OriginalCustomerCode",
                "CustomerName",
                "Date",
                "PRT_Product_Code",
                "ProductCode",
                "ProductName",
                "Quantity",
                "OverallMappingStatus",
                "Sheet"
            ]

            st.dataframe(
                final[
                    preview_columns
                ].head(50),
                use_container_width=True
            )


            # ====================================================
            # 17) Parse Summary
            # ====================================================

            with st.expander(
                "📄 Worksheet Parse Summary"
            ):

                st.code(
                    "\n".join(parse_log)
                )


            # ====================================================
            # 18) Unmapped Customer Summary
            # ====================================================

            with st.expander(
                "⚠️ Unmapped Customers",
                expanded=(
                    customer_unmapped_count > 0
                )
            ):

                if unmapped_customers.empty:

                    st.success(
                        "All customers were mapped."
                    )

                else:

                    unmapped_customer_summary = (
                        unmapped_customers[
                            [
                                "OriginalCustomerCode",
                                "CustomerName",
                                "Sheet"
                            ]
                        ]
                        .drop_duplicates()
                        .sort_values(
                            [
                                "OriginalCustomerCode",
                                "CustomerName"
                            ]
                        )
                        .reset_index(drop=True)
                    )

                    st.dataframe(
                        unmapped_customer_summary,
                        use_container_width=True
                    )


            # ====================================================
            # 19) Unmapped SKU Summary
            # ====================================================

            with st.expander(
                "⚠️ Unmapped SKUs",
                expanded=(
                    sku_unmapped_count > 0
                )
            ):

                if unmapped_skus.empty:

                    st.success(
                        "All SKUs were mapped."
                    )

                else:

                    unmapped_sku_summary = (
                        unmapped_skus[
                            [
                                "ProductCode",
                                "ProductName",
                                "Sheet"
                            ]
                        ]
                        .drop_duplicates()
                        .sort_values(
                            [
                                "ProductCode",
                                "ProductName"
                            ]
                        )
                        .reset_index(drop=True)
                    )

                    st.dataframe(
                        unmapped_sku_summary,
                        use_container_width=True
                    )


            # ====================================================
            # 20) Both Customer and SKU Unmapped
            # ====================================================

            with st.expander(
                "🚨 Customer and SKU Both Unmapped",
                expanded=(
                    both_unmapped_count > 0
                )
            ):

                if both_unmapped_records.empty:

                    st.success(
                        "No records have both "
                        "customer and SKU unmapped."
                    )

                else:

                    st.warning(
                        f"{both_unmapped_count} rows have "
                        "both customer and SKU unmapped. "
                        "These rows are retained in the output."
                    )

                    st.dataframe(
                        both_unmapped_records[
                            [
                                "OriginalCustomerCode",
                                "CustomerName",
                                "ProductCode",
                                "ProductName",
                                "Quantity",
                                "Date",
                                "Sheet"
                            ]
                        ],
                        use_container_width=True
                    )


            # ====================================================
            # 21) Prepare Main Output
            # ====================================================

            export_columns = [
                "Type",
                "Action",
                "GroupCode",
                "GroupName",
                "CustomerCode",
                "CustomerName",
                "Date",
                "PRT_Product_Code",
                "ProductCode",
                "ProductName",
                "Quantity"
            ]

            output_buffer = io.BytesIO()

            with pd.ExcelWriter(
                output_buffer,
                engine="openpyxl"
            ) as writer:

                final[
                    export_columns
                ].to_excel(
                    writer,
                    index=False,
                    header=False,
                    sheet_name="Output"
                )

            output_buffer.seek(0)


            # ====================================================
            # 22) Download Main Output
            # ====================================================

            st.download_button(
                label="📥 Download Processed File",
                data=output_buffer.getvalue(),
                file_name=OUTPUT_FILE_NAME,
                mime=(
                    "application/vnd."
                    "openxmlformats-officedocument."
                    "spreadsheetml.sheet"
                ),
                key="ruixing_night_download"
            )


            # ====================================================
            # 23) Prepare Mapping Review File
            # ====================================================

            review_buffer = io.BytesIO()

            with pd.ExcelWriter(
                review_buffer,
                engine="openpyxl"
            ) as writer:

                # All processed rows
                final[
                    preview_columns
                ].to_excel(
                    writer,
                    index=False,
                    sheet_name="All Records"
                )

                # Unmapped customers
                unmapped_customers[
                    [
                        "OriginalCustomerCode",
                        "CustomerName",
                        "CustomerCode",
                        "ProductCode",
                        "ProductName",
                        "Quantity",
                        "Date",
                        "Sheet",
                        "OverallMappingStatus"
                    ]
                ].to_excel(
                    writer,
                    index=False,
                    sheet_name="Unmapped Customers"
                )

                # Unmapped SKUs
                unmapped_skus[
                    [
                        "OriginalCustomerCode",
                        "CustomerName",
                        "ProductCode",
                        "ProductName",
                        "PRT_Product_Code",
                        "Quantity",
                        "Date",
                        "Sheet",
                        "OverallMappingStatus"
                    ]
                ].to_excel(
                    writer,
                    index=False,
                    sheet_name="Unmapped SKUs"
                )

                # Both unmapped
                both_unmapped_records[
                    [
                        "OriginalCustomerCode",
                        "CustomerName",
                        "ProductCode",
                        "ProductName",
                        "Quantity",
                        "Date",
                        "Sheet",
                        "OverallMappingStatus"
                    ]
                ].to_excel(
                    writer,
                    index=False,
                    sheet_name="Both Unmapped"
                )

            review_buffer.seek(0)


            # ====================================================
            # 24) Download Mapping Review
            # ====================================================

            st.download_button(
                label="📥 Download Mapping Review",
                data=review_buffer.getvalue(),
                file_name=(
                    "30010185_瑞星翰德_"
                    "mapping_review.xlsx"
                ),
                mime=(
                    "application/vnd."
                    "openxmlformats-officedocument."
                    "spreadsheetml.sheet"
                ),
                key="ruixing_night_review_download"
            )


        # ========================================================
        # 25) Error Handling
        # ========================================================

        except ImportError as error:

            st.error(
                "Excel engine is missing.\n\n"
                "Please install the required packages:\n\n"
                "pip install pandas openpyxl xlrd\n\n"
                f"Technical detail: {error}"
            )

        except ValueError as error:

            st.error(
                "File structure or mapping error:\n\n"
                f"{error}"
            )

        except Exception as error:

            st.exception(error)

elif transformation_choice == "30010316 大倉捷":
    import re
    import pandas as pd
    import streamlit as st

    # ---- Uploaders (allow .xls / .xlsx)
    raw_data_file = st.file_uploader("Upload Raw Sales Data (.xls/.xlsx)", type=["xls","xlsx"], key="dakangjie_raw")
    mapping_file  = st.file_uploader("Upload Mapping File (.xls/.xlsx)",  type=["xls","xlsx"], key="dakangjie_map")

    if raw_data_file is not None and mapping_file is not None:
        # -------- Engines (.xls needs xlrd) --------
        def pick_engine(uploaded):
            return "xlrd" if uploaded and uploaded.name.lower().endswith(".xls") else None
        raw_eng = pick_engine(raw_data_file)
        map_eng = pick_engine(mapping_file)

        # -------- Helpers --------
        def extract_end_date(df: pd.DataFrame) -> str | None:
            """
            Find '貨單日期: 114/07/28 至 114/07/31' and return the right-hand date as YYYYMMDD.
            """
            for r in range(min(12, len(df))):
                for c in range(min(6, df.shape[1])):
                    s = str(df.iat[r, c]) if pd.notna(df.iat[r, c]) else ""
                    m = re.search(r'貨單日期[:：]\s*(\d{3})/(\d{2})/(\d{2})\s*至\s*(\d{3})/(\d{2})/(\d{2})', s)
                    if m:
                        y = int(m.group(4)) + 1911
                        mth = int(m.group(5))
                        d = int(m.group(6))
                        return f"{y:04d}{mth:02d}{d:02d}"
            return None

        def unique_only_map(df, key_col, val_col, normalize=lambda s: s):
            tmp = df[[key_col, val_col]].dropna().copy()
            tmp["key"] = tmp[key_col].astype(str).map(normalize)
            tmp["val"] = tmp[val_col].astype(str).str.strip()
            tmp = tmp.drop_duplicates(subset="key", keep="first")
            return dict(zip(tmp["key"], tmp["val"]))

        norm_code = lambda s: str(s).strip().upper().replace(" ", "").replace(".0", "")
        norm_sku  = lambda s: str(s).strip().upper()

        # -------- 1) Parse relevant sheets (the report is on 工作表2 in your sample) --------
        xls = pd.ExcelFile(raw_data_file, engine=raw_eng)
        sheets = xls.sheet_names

        def parse_sheet(sheet_name: str) -> pd.DataFrame:
            df = pd.read_excel(raw_data_file, sheet_name=sheet_name, header=None, engine=raw_eng)
            if df.empty:
                return pd.DataFrame()

            date_ymd = extract_end_date(df)
            if date_ymd is None:
                # Skip sheets with no date range (likely not the report)
                return pd.DataFrame()

            recs = []
            current_code = ""
            current_name = ""

            for r in range(len(df)):
                c0 = df.iat[r, 0] if df.shape[1] > 0 else None
                c1 = df.iat[r, 1] if df.shape[1] > 1 else None
                c2 = df.iat[r, 2] if df.shape[1] > 2 else None  # 銷貨數量
                c3 = df.iat[r, 3] if df.shape[1] > 3 else None  # 退貨數量
                c4 = df.iat[r, 4] if df.shape[1] > 4 else None  # 合計數量

                s0 = str(c0).strip() if pd.notna(c0) else ""

                # New product header line e.g. "貨品編號:B0008  貨品名稱:馬爹利(名仕) MARTELL"
                if s0.startswith("貨品編號:"):
                    m = re.search(r'貨品編號[:：]\s*([A-Za-z0-9\-]+)\s+貨品名稱[:：]\s*(.+)', s0)
                    if m:
                        current_code = m.group(1).strip().upper()
                        current_name = m.group(2).strip()
                    else:
                        # Fallback if formatting is odd
                        parts = re.split(r'\s{2,}', s0.replace("貨品編號:", "").replace("貨品名稱:", " ").strip(), maxsplit=1)
                        current_code = parts[0].strip().upper() if parts else ""
                        current_name = parts[1].strip() if len(parts) > 1 else (str(c1).strip() if isinstance(c1, str) else "")
                    continue

                if s0 in ("小計", "客戶編號", "總計"):
                    continue

                # Customer detail line under the current product
                if current_code and s0 and re.match(r'^[A-Za-z0-9\-]+$', s0) and isinstance(c1, str):
                    # Prefer '合計數量' if present; otherwise compute 銷貨 - 退貨
                    qty = pd.to_numeric(c4, errors="coerce")
                    if pd.isna(qty):
                        sales = pd.to_numeric(c2, errors="coerce")
                        returns = pd.to_numeric(c3, errors="coerce")
                        sales = 0 if pd.isna(sales) else sales
                        returns = 0 if pd.isna(returns) else returns
                        qty = sales - returns
                    if pd.notna(qty) and qty != 0:
                        recs.append({
                            "Date": date_ymd,
                            "CustomerCode_ext": s0,
                            "CustomerName": str(c1).strip(),
                            "ProductCode": current_code,
                            "ProductName": current_name,
                            "Quantity": int(qty)
                        })

            return pd.DataFrame(recs)

        frames, parse_log = [], []
        for s in sheets:
            try:
                t = parse_sheet(s)
                if not t.empty:
                    frames.append(t)
                parse_log.append(f"{s}: {len(t)} rows")
            except Exception as e:
                parse_log.append(f"{s}: ERROR → {e}")

        if not frames:
            st.error("No valid rows found.\n\nParse summary:\n" + "\n".join(parse_log))
            st.stop()

        df_all = pd.concat(frames, ignore_index=True)

        # -------- 2) Mappings using Composite Keys --------
        cust_map = pd.read_excel(mapping_file, sheet_name="Customer Mapping", dtype=str, engine=map_eng)
        sku_map  = pd.read_excel(mapping_file, sheet_name="SKU Mapping",    dtype=str, engine=map_eng)

        cust_map["ASI_CRM_Mapping_Cust_No__c"] = normalize_key(cust_map["ASI_CRM_Mapping_Cust_No__c"])
        sku_map["ASI_CRM_Mapping_Cust_Code__c"] = normalize_key(sku_map["ASI_CRM_Mapping_Cust_Code__c"])

        # Customer mapping
        df_customer_mapping = cust_map[normalize_key(cust_map["ASI_CRM_Mapping_Cust_No__c"]) == "30010316"].copy()
        df_customer_mapping['CompositeKey'] = normalize_key(df_customer_mapping['ASI_CRM_Offtake_Customer_No__c']) + '|' + normalize_key(df_customer_mapping['ASI_CRM_Mapping_Cust_No__c'])
        df_customer_mapping = df_customer_mapping.drop_duplicates(subset=['CompositeKey'])

        df_all["CustomerCode_norm"] = df_all["CustomerCode_ext"].map(norm_code)
        df_all['Cust_CompositeKey'] = normalize_key(df_all['CustomerCode_norm']) + '|' + '30010316'

        df_all = df_all.merge(
            df_customer_mapping[['CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c']],
            left_on='Cust_CompositeKey',
            right_on='CompositeKey',
            how='left'
        )

        df_all["CustomerCode"] = df_all["ASI_CRM_JDE_Cust_No_Formula__c"].fillna("")
        df_all.drop(columns=['Cust_CompositeKey', 'CompositeKey', 'ASI_CRM_JDE_Cust_No_Formula__c'], inplace=True)

        # SKU mapping
        df_sku_mapping = sku_map[normalize_key(sku_map["ASI_CRM_Mapping_Cust_Code__c"]) == "30010316"].copy()
        df_sku_mapping['CompositeKey'] = normalize_key(df_sku_mapping['ASI_CRM_Offtake_Product__c']) + '|' + normalize_key(df_sku_mapping['ASI_CRM_Mapping_Cust_Code__c'])
        df_sku_mapping = df_sku_mapping.drop_duplicates(subset=['CompositeKey'])

        df_all["ProductCode_norm"] = df_all["ProductCode"].map(norm_sku)
        df_all['Prod_CompositeKey'] = normalize_key(df_all['ProductCode_norm']) + '|' + '30010316'

        df_all = df_all.merge(
            df_sku_mapping[['CompositeKey', 'ASI_CRM_SKU_Code__c']],
            left_on='Prod_CompositeKey',
            right_on='CompositeKey',
            how='left'
        )

        df_all["PRT_Product_Code"] = df_all["ASI_CRM_SKU_Code__c"].fillna("")
        df_all.drop(columns=['Prod_CompositeKey', 'CompositeKey', 'ASI_CRM_SKU_Code__c'], inplace=True)

        # -------- 3) Assemble final + aggregate duplicates --------
        final = pd.DataFrame({
            "Type": "INV",
            "Action": "U",
            "GroupCode": "30010316",
            "GroupName": "大倉捷",
            "CustomerCode": df_all["CustomerCode"],
            "CustomerName": df_all["CustomerName"],
            "Date": df_all["Date"],
            "PRT_Product_Code": df_all["PRT_Product_Code"],
            "ProductCode": df_all["ProductCode_norm"],
            "ProductName": df_all["ProductName"],
            "Quantity": df_all["Quantity"].astype(int),
        })

        final = protect_unmapped_values(final)
        final = final.groupby(
            ["Type","Action","GroupCode","GroupName",
             "CustomerCode","CustomerName","Date",
             "PRT_Product_Code","ProductCode","ProductName"],
            as_index=False,
            dropna=False
        )["Quantity"].sum().sort_values(["ProductCode","CustomerName"]).reset_index(drop=True)

        # -------- UI --------
        st.write("✅ Processed Data Preview (first 20 rows):")
        show_mapping_preview(final, max_rows=20)

        with st.expander("🔎 Parse & Mapping Summary"):
            unmapped_cust = int((final["CustomerCode"] == "").sum())
            unmapped_sku  = int((final["PRT_Product_Code"] == "").sum())
            st.code("\n".join(parse_log))
            st.write(f"Total rows: {len(final)} | Unmapped customers: {unmapped_cust} | Unmapped SKUs: {unmapped_sku}")

        # -------- Download (no headers, no index) --------
        export_cols = ["Type","Action","GroupCode","GroupName",
                       "CustomerCode","CustomerName","Date",
                       "PRT_Product_Code","ProductCode","ProductName","Quantity"]
        out_name = "30010316_大倉捷_transformation.xlsx"
        final[export_cols].to_excel(out_name, index=False, header=False)
        with open(out_name, "rb") as f:
            st.download_button("📥 Download Processed File", f, file_name=out_name)

elif transformation_choice == "30020076 酒國英豪":
    import re
    import pandas as pd
    import streamlit as st

    # ---- Uploaders (allow .xls / .xlsx)
    raw_data_file = st.file_uploader("Upload Raw Sales Data (.xls/.xlsx)", type=["xls","xlsx"], key="jiuguo_raw")
    mapping_file  = st.file_uploader("Upload Mapping File (.xls/.xlsx)",  type=["xls","xlsx"], key="jiuguo_map")

    if raw_data_file is not None and mapping_file is not None:
        # -------- Engines (.xls needs xlrd) --------
        def pick_engine(uploaded):
            return "xlrd" if uploaded and uploaded.name.lower().endswith(".xls") else None
        raw_eng = pick_engine(raw_data_file)
        map_eng = pick_engine(mapping_file)

        # -------- Helpers --------
        def is_table_header(df, r: int) -> bool:
            """
            Expect a block header like:
            單據日期 | 單據編號 | 客戶編號 | 客戶簡稱 | 數量(或 數量/Units)
            """
            get = lambda c: str(df.iat[r, c]).strip() if (c < df.shape[1] and pd.notna(df.iat[r, c])) else ""
            c0, c1, c2, c3, c4 = get(0), get(1), get(2), get(3), get(4)
            if c0 == "單據日期" and c1 == "單據編號" and c2 == "客戶編號" and c3 in ("客戶簡稱", "客戶名稱") and ("數量" in c4):
                return True
            return False
        def to_ymd(x) -> str:
            """
            Convert date to YYYYMMDD.
            
            Supports:
            - Gregorian: 2026/09/01, 2026-09-01
            - Minguo:    115/09/01, 115-09-01
            - pandas Timestamp
            
            Returns blank if conversion fails.
            """
            if pd.isna(x):
                return ""
            
            if isinstance(x, pd.Timestamp):
                return x.strftime("%Y%m%d")
            
            s = str(x).strip()
            
            m = re.match(
                r'^(\d{2,4})[/-](\d{1,2})[/-](\d{1,2})$',
                s
            )
            
            if m:
                year = int(m.group(1))
                month = int(m.group(2))
                day = int(m.group(3))
        
                # 民國年 -> 西元年
                if year < 1911:
                    year += 1911
        
                try:
                    dt = pd.Timestamp(
                        year=year,
                        month=month,
                        day=day
                    )
                    return dt.strftime("%Y%m%d")
        
                except Exception:
                    return ""
        
            try:
                dt = pd.to_datetime(
                    s,
                    errors="coerce"
                )
        
                return (
                    dt.strftime("%Y%m%d")
                    if pd.notna(dt)
                    else ""
                )
        
            except Exception:
                return ""
       
    

    
        
        def unique_only_map(df, key_col, val_col, normalize=lambda s: s, group_col=None):
            """Build key->val map taking the first value for each key."""
            if group_col:
                # Check if group_col is a column name or a literal value
                if group_col in df.columns:
                    tmp = df[[key_col, val_col, group_col]].dropna().copy()
                    tmp["key"] = tmp[key_col].astype(str).map(normalize) + "|" + tmp[group_col].astype(str)
                else:
                    tmp = df[[key_col, val_col]].dropna().copy()
                    tmp["key"] = tmp[key_col].astype(str).map(normalize) + "|" + str(group_col)
            else:
                tmp = df[[key_col, val_col]].dropna().copy()
                tmp["key"] = tmp[key_col].astype(str).map(normalize)
            tmp["val"] = tmp[val_col].astype(str).str.strip()
            tmp = tmp.drop_duplicates(subset="key", keep="first")
            return dict(zip(tmp["key"], tmp["val"]))

        norm_code = lambda s: str(s).strip().upper().replace(" ", "").replace(".0", "")
        norm_sku  = lambda s: str(s).strip().upper()

               # ============================================================
        # 1) Parse all sheets
        #
        # Support TWO 酒國英豪 templates:
        #
        # Template A:
        #   貨品編號: XXX ...
        #   單據日期 | 單據編號 | 客戶編號 | 客戶簡稱 | 數量
        #
        # Template B:
        #   起瓦士報表 / flat table format
        #   Date / Customer / Product / Quantity are in same table
        # ============================================================


        def clean_text(x):
            if pd.isna(x):
                return ""

            return (
                str(x)
                .replace("\u3000", " ")
                .replace("\xa0", " ")
                .strip()
            )


        # ============================================================
        # Template A - Original 酒國英豪 format
        # ============================================================

        def parse_old_template(df, sheet_name):

            recs = []

            current_prod_code = ""
            current_prod_name = ""

            for r in range(len(df)):

                c0 = (
                    clean_text(df.iat[r, 0])
                    if df.shape[1] > 0
                    else ""
                )

               # ----------------------------------------------------
               # ----------------------------------------------------
                # Product header
                #
                # Supports:
                #
                # 貨品編號:B05001-055 禮炮王者之鎖1.08L
                # 貨品編號:B05001-055禮炮王者之鎖1.08L
                # 貨品編號:B05001-055 貨品名稱:禮炮王者之鎖1.08L
                # 貨品編號:B05001-055貨品名稱:禮炮王者之鎖1.08L
                #
                # ProductCode format:
                # Letter + 5 digits + "-" + 3 digits
                # Example: B05001-055
                # ----------------------------------------------------
                
                if c0.startswith("貨品編號:") or c0.startswith("貨品編號："):
                
                    # Remove "貨品編號:"
                    temp = re.sub(
                        r"^貨品編號\s*[:：]\s*",
                        "",
                        c0
                    ).strip()
                
                    # ------------------------------------------------
                    # Extract Product Code by its numeric pattern
                    # Example:
                    # B05001-055禮炮王者之鎖1.08L
                    #
                    # Code = B05001-055
                    # Remaining = 禮炮王者之鎖1.08L
                    # ------------------------------------------------
                
                    code_match = re.match(
                        r"^([A-Za-z]\d{5}-\d{3})",
                        temp
                    )
                
                    if code_match:
                
                        current_prod_code = (
                            code_match
                            .group(1)
                            .strip()
                            .upper()
                        )
                
                        # Everything after ProductCode
                        current_prod_name = (
                            temp[
                                code_match.end():
                            ]
                            .strip()
                        )
                
                        # Remove optional "貨品名稱:"
                        current_prod_name = re.sub(
                            r"^貨品名稱\s*[:：]\s*",
                            "",
                            current_prod_name
                        ).strip()
                
                    else:
                
                        # ------------------------------------------------
                        # Fallback:
                        # if code format is different from expected
                        # ------------------------------------------------
                
                        fallback = re.match(
                            r"^([A-Za-z0-9\-_]+)\s*(.*)$",
                            temp
                        )
                
                        if fallback:
                
                            current_prod_code = (
                                fallback
                                .group(1)
                                .strip()
                                .upper()
                            )
                
                            current_prod_name = (
                                fallback
                                .group(2)
                                .strip()
                            )
                
                            current_prod_name = re.sub(
                                r"^貨品名稱\s*[:：]\s*",
                                "",
                                current_prod_name
                            ).strip()
                
                        else:
                
                            current_prod_code = ""
                            current_prod_name = ""
                
                    continue

                # ----------------------------------------------------
                # Detail header
                # ----------------------------------------------------

                if is_table_header(df, r):

                    i = r + 1

                    while i < len(df):

                        row = df.iloc[i]

                        s00 = (
                            clean_text(row.iloc[0])
                            if len(row) > 0
                            else ""
                        )

                        # Next block / end
                        if (
                            s00.startswith("貨品編號:")
                            or s00.startswith("貨品編號：")
                        ):
                            break

                        # Completely blank
                        first_four_blank = True

                        for c in range(
                            min(4, len(row))
                        ):

                            if clean_text(
                                row.iloc[c]
                            ):
                                first_four_blank = False
                                break

                        if first_four_blank:
                            break


                        date_cell = (
                            row.iloc[0]
                            if len(row) > 0
                            else None
                        )

                        doc_no = (
                            clean_text(row.iloc[1])
                            if len(row) > 1
                            else ""
                        )

                        cust_ext = (
                            clean_text(row.iloc[2])
                            if len(row) > 2
                            else ""
                        )

                        cust_name = (
                            clean_text(row.iloc[3])
                            if len(row) > 3
                            else ""
                        )

                        qty_val = (
                            pd.to_numeric(
                                row.iloc[4],
                                errors="coerce"
                            )
                            if len(row) > 4
                            else None
                        )


                        if (
                            current_prod_code
                            and cust_name
                            and pd.notna(qty_val)
                            and qty_val != 0
                        ):

                            ymd = to_ymd(
                                date_cell
                            )


                            # Return
                            is_return = any(
                                x in doc_no
                                for x in (
                                    "銷退",
                                    "退回",
                                    "退貨",
                                    "銷售退回"
                                )
                            )


                            qty = (
                                -abs(int(qty_val))
                                if is_return
                                else int(qty_val)
                            )


                            recs.append({

                                "Date":
                                    ymd,

                                "CustomerCode_ext":
                                    cust_ext,

                                "CustomerName":
                                    cust_name,

                                "ProductCode":
                                    current_prod_code,

                                "ProductName":
                                    current_prod_name,

                                "Quantity":
                                    qty,

                                "DocNo":
                                    doc_no,

                                "Sheet":
                                    sheet_name,

                                "Template":
                                    "Original"
                            })


                        i += 1


            return pd.DataFrame(recs)


        # ============================================================
        # Template B - 起瓦士 / Flat-table format
        # ============================================================

        def parse_chivas_template(df, sheet_name):

            # --------------------------------------------------------
            # Possible header names
            # --------------------------------------------------------

            aliases = {

                "date": [
                    "單據日期",
                    "日期",
                    "貨單日期",
                    "銷售日期",
                    "出貨日期"
                ],

                "doc": [
                    "單據編號",
                    "單號",
                    "貨單編號",
                    "銷貨單號"
                ],

                "cust_code": [
                    "客戶編號",
                    "客戶代號",
                    "客戶編碼"
                ],

                "cust_name": [
                    "客戶簡稱",
                    "客戶名稱",
                    "客戶名"
                ],

                "product_code": [
                    "貨品編號",
                    "產品編號",
                    "商品編號",
                    "品號",
                    "產品代號"
                ],

                "product_name": [
                    "貨品名稱",
                    "產品名稱",
                    "商品名稱",
                    "品名",
                    "名稱規格"
                ],

                "qty": [
                    "數量",
                    "銷售數量",
                    "出貨數量",
                    "實銷",
                    "數量(瓶)",
                    "數量（瓶）"
                ]
            }


            # --------------------------------------------------------
            # Find table header
            # --------------------------------------------------------

            header_idx = None
            column_map = {}


            for r in range(
                min(50, len(df))
            ):

                detected = {}


                for c in range(
                    df.shape[1]
                ):

                    value = clean_text(
                        df.iat[r, c]
                    )


                    if not value:
                        continue


                    for field, candidates in aliases.items():

                        if any(
                            candidate == value
                            or candidate in value
                            for candidate in candidates
                        ):

                            if field not in detected:
                                detected[field] = c


                # Need at least:
                # date + customer + product + quantity
                required_found = (

                    "date" in detected

                    and (
                        "cust_code" in detected
                        or "cust_name" in detected
                    )

                    and "product_code" in detected

                    and "qty" in detected

                )


                if required_found:

                    header_idx = r
                    column_map = detected
                    break


            if header_idx is None:

                return pd.DataFrame()


            # Debug / future maintenance
            st.caption(
                f"Detected 起瓦士 template header "
                f"at row {header_idx + 1}"
            )


            recs = []


            # --------------------------------------------------------
            # Read transactions
            # --------------------------------------------------------

            for r in range(
                header_idx + 1,
                len(df)
            ):

                row = df.iloc[r]


                def get_value(field):

                    col = column_map.get(
                        field
                    )

                    if col is None:
                        return None

                    if col >= len(row):
                        return None

                    return row.iloc[col]


                date_raw = get_value(
                    "date"
                )

                date_text = clean_text(
                    date_raw
                )


                # ----------------------------------------------------
                # Only actual transaction rows
                # ----------------------------------------------------

                if not re.fullmatch(
                    r"\d{2,4}[/-]\d{1,2}[/-]\d{1,2}",
                    date_text
                ):
                    continue


                customer_code = clean_text(
                    get_value(
                        "cust_code"
                    )
                )

                customer_name = clean_text(
                    get_value(
                        "cust_name"
                    )
                )

                product_code = clean_text(
                    get_value(
                        "product_code"
                    )
                ).upper()

                product_name = clean_text(
                    get_value(
                        "product_name"
                    )
                )

                doc_no = clean_text(
                    get_value(
                        "doc"
                    )
                )


                qty = pd.to_numeric(
                    get_value(
                        "qty"
                    ),
                    errors="coerce"
                )


                if (
                    not product_code
                    or pd.isna(qty)
                    or qty == 0
                ):
                    continue


                # ----------------------------------------------------
                # Return logic
                # ----------------------------------------------------

                is_return = any(
                    word in doc_no
                    for word in (
                        "銷退",
                        "退貨",
                        "退回",
                        "銷售退回"
                    )
                )


                qty = (
                    -abs(int(qty))
                    if is_return
                    else int(qty)
                )


                recs.append({

                    "Date":
                        to_ymd(
                            date_raw
                        ),

                    "CustomerCode_ext":
                        customer_code,

                    "CustomerName":
                        customer_name,

                    "ProductCode":
                        product_code,

                    "ProductName":
                        product_name,

                    "Quantity":
                        qty,

                    "DocNo":
                        doc_no,

                    "Sheet":
                        sheet_name,

                    "Template":
                        "Chivas"
                })


            return pd.DataFrame(
                recs
            )


        # ============================================================
        # Auto detect per sheet
        # ============================================================

        xls = pd.ExcelFile(
            raw_data_file,
            engine=raw_eng
        )

        sheets = xls.sheet_names

        frames = []
        parse_log = []


        for sheet in sheets:

            try:

                df_sheet = pd.read_excel(
                    raw_data_file,
                    sheet_name=sheet,
                    header=None,
                    engine=raw_eng
                )


                if df_sheet.empty:

                    parse_log.append(
                        f"{sheet}: empty"
                    )

                    continue


                # ----------------------------------------------------
                # Try original format first
                # ----------------------------------------------------

                old_part = parse_old_template(
                    df_sheet,
                    sheet
                )


                if not old_part.empty:

                    frames.append(
                        old_part
                    )

                    parse_log.append(
                        f"{sheet}: "
                        f"Original template → "
                        f"{len(old_part)} rows"
                    )

                    continue


                # ----------------------------------------------------
                # Try 起瓦士 format
                # ----------------------------------------------------

                chivas_part = (
                    parse_chivas_template(
                        df_sheet,
                        sheet
                    )
                )


                if not chivas_part.empty:

                    frames.append(
                        chivas_part
                    )

                    parse_log.append(
                        f"{sheet}: "
                        f"Chivas template → "
                        f"{len(chivas_part)} rows"
                    )

                    continue


                parse_log.append(
                    f"{sheet}: "
                    "No supported template detected"
                )


            except Exception as e:

                parse_log.append(
                    f"{sheet}: ERROR → {e}"
                )


        # ============================================================
        # Combine
        # ============================================================

        if not frames:

            st.error(
                "No valid rows found in any sheet."
            )

            st.code(
                "\n".join(
                    parse_log
                )
            )

            st.stop()


        raw_extracted = pd.concat(
            frames,
            ignore_index=True
        )

        # -------- 2) Mappings (unique-only; prefer 30020076, then global) --------
        cust_map = pd.read_excel(mapping_file, sheet_name="Customer Mapping", dtype=str, engine=map_eng)
        sku_map  = pd.read_excel(mapping_file, sheet_name="SKU Mapping",    dtype=str, engine=map_eng)

        cust_map["ASI_CRM_Mapping_Cust_No__c"] = normalize_key(cust_map["ASI_CRM_Mapping_Cust_No__c"])
        sku_map["ASI_CRM_Mapping_Cust_Code__c"] = normalize_key(sku_map["ASI_CRM_Mapping_Cust_Code__c"])

        cust_f = cust_map[normalize_key(cust_map["ASI_CRM_Mapping_Cust_No__c"]) == "30020076"].copy()
        sku_f  = sku_map[normalize_key(sku_map["ASI_CRM_Mapping_Cust_Code__c"]) == "30020076"].copy()

        m_cust_f = unique_only_map(cust_f,  "ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", norm_code, group_col="30020076")
        m_cust_g = unique_only_map(cust_map,"ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", norm_code, group_col="ASI_CRM_Mapping_Cust_No__c")
        m_sku_f  = unique_only_map(sku_f,   "ASI_CRM_Offtake_Product__c",     "ASI_CRM_SKU_Code__c",           norm_sku, group_col="30020076")
        m_sku_g  = unique_only_map(sku_map, "ASI_CRM_Offtake_Product__c",     "ASI_CRM_SKU_Code__c",           norm_sku, group_col="ASI_CRM_Mapping_Cust_Code__c")

        df_m = raw_extracted.copy()
        df_m["CustomerCode_norm"] = df_m["CustomerCode_ext"].map(norm_code)
        df_m["CustomerCode"] = (df_m["CustomerCode_norm"] + '|30020076').map(m_cust_f).fillna(
                                df_m["CustomerCode_norm"].map(m_cust_g)).fillna("")   # leave blank if unmapped

        df_m["ProductCode_norm"] = df_m["ProductCode"].map(norm_sku)
        df_m["PRT_Product_Code"] = (df_m["ProductCode_norm"] + '|30020076').map(m_sku_f).fillna(
                                    df_m["ProductCode_norm"].map(m_sku_g)).fillna("")

        # -------- 3) Assemble final + aggregate (keep DocNo in group to avoid merging invoices) --------
        final = pd.DataFrame({
            "Type": "INV",
            "Action": "U",
            "GroupCode": "30020076",
            "GroupName": "酒國英豪",
            "CustomerCode": df_m["CustomerCode"],
            "CustomerName": df_m["CustomerName"],
            "Date": df_m["Date"],
            "PRT_Product_Code": df_m["PRT_Product_Code"],
            "ProductCode": df_m["ProductCode_norm"],
            "ProductName": df_m["ProductName"],
            "Quantity": df_m["Quantity"].astype(int),
            "DocNo": df_m["DocNo"],
            "Sheet": df_m["Sheet"]
        })

        final = protect_unmapped_values(final)
        final = final.groupby(
            ["Type","Action","GroupCode","GroupName",
             "CustomerCode","CustomerName","Date",
             "PRT_Product_Code","ProductCode","ProductName","DocNo","Sheet"],
            as_index=False,
            dropna=False
        )["Quantity"].sum().sort_values(["Date","ProductCode","CustomerName","DocNo"]).reset_index(drop=True)

        # -------- UI --------
        st.write("✅ Processed Data Preview (first 20 rows):")
        show_mapping_preview(final, max_rows=20)

        with st.expander("🔎 Parse & Mapping Summary"):
            unmapped_cust = int((final["CustomerCode"] == "").sum())
            unmapped_sku  = int((final["PRT_Product_Code"] == "").sum())
            st.code("\n".join(parse_log))
            st.write(f"Total rows: {len(final)} | Unmapped customers: {unmapped_cust} | Unmapped SKUs: {unmapped_sku}")

        # -------- Download (no headers, no index). Exclude DocNo/Sheet per your standard. --------
        export_cols = ["Type","Action","GroupCode","GroupName",
                       "CustomerCode","CustomerName","Date",
                       "PRT_Product_Code","ProductCode","ProductName","Quantity"]
        out_name = "30020076_酒國英豪_transformation.xlsx"
        final[export_cols].to_excel(out_name, index=False, header=False)
        with open(out_name, "rb") as f:
            st.download_button("📥 Download Processed File", f, file_name=out_name)

elif transformation_choice == "30030021 合歡 ON":
    import re
    import pandas as pd
    import streamlit as st
    from io import BytesIO

    # ============================================================
    # Uploaders
    # ============================================================

    raw_data_file = st.file_uploader(
        "Upload Raw Sales Data (.xls/.xlsx)",
        type=["xls", "xlsx"],
        key="hehuan_on_raw"
    )

    mapping_file = st.file_uploader(
        "Upload Mapping File (.xls/.xlsx)",
        type=["xls", "xlsx"],
        key="hehuan_on_map"
    )


    if raw_data_file is not None and mapping_file is not None:

        # ========================================================
        # Helpers
        # ========================================================

        def pick_engine(uploaded):

            name = (uploaded.name or "").lower()

            if name.endswith(".xlsx") or ".xlsx" in name:
                return "openpyxl"

            if name.endswith(".xls"):
                return "xlrd"

            return None


        def to_buffer(uploaded_file):

            data = uploaded_file.read()

            return data, BytesIO(data)


        def read_excel_safe(
            buf_bytes,
            sheet_name=0,
            header=None,
            engine=None,
            **kwargs
        ):

            try:

                return pd.read_excel(
                    BytesIO(buf_bytes),
                    sheet_name=sheet_name,
                    header=header,
                    engine=engine,
                    **kwargs
                )

            except Exception:

                try:

                    return pd.read_excel(
                        BytesIO(buf_bytes),
                        sheet_name=sheet_name,
                        header=header,
                        **kwargs
                    )

                except Exception:

                    alt = (
                        "openpyxl"
                        if engine == "xlrd"
                        else "xlrd"
                    )

                    return pd.read_excel(
                        BytesIO(buf_bytes),
                        sheet_name=sheet_name,
                        header=header,
                        engine=alt,
                        **kwargs
                    )


        def excel_file_safe(
            buf_bytes,
            engine=None
        ):

            try:

                return pd.ExcelFile(
                    BytesIO(buf_bytes),
                    engine=engine
                )

            except Exception:

                try:

                    return pd.ExcelFile(
                        BytesIO(buf_bytes)
                    )

                except Exception:

                    alt = (
                        "openpyxl"
                        if engine == "xlrd"
                        else "xlrd"
                    )

                    return pd.ExcelFile(
                        BytesIO(buf_bytes),
                        engine=alt
                    )


        def minguo_to_ymd(value):

            if pd.isna(value):
                return ""

            s = str(value).strip()

            match = re.fullmatch(
                r"(\d{2,4})/(\d{1,2})/(\d{1,2})",
                s
            )

            if match:

                year = int(match.group(1))
                month = int(match.group(2))
                day = int(match.group(3))

                if year < 1911:
                    year += 1911

                try:

                    return pd.Timestamp(
                        year=year,
                        month=month,
                        day=day
                    ).strftime("%Y%m%d")

                except Exception:
                    return ""

            try:

                dt = pd.to_datetime(
                    s,
                    errors="coerce"
                )

                if pd.notna(dt):
                    return dt.strftime("%Y%m%d")

            except Exception:
                pass

            return ""


        def norm_code(value):

            return (
                str(value)
                .strip()
                .upper()
                .replace(" ", "")
                .replace(".0", "")
            )


        def norm_sku(value):

            return (
                str(value)
                .strip()
                .upper()
            )


        # ========================================================
        # Summary / subtotal detector
        # ========================================================

        TOTAL_KEYWORDS = [
            "小計",
            "合計",
            "總計",
            "台幣合計",
            "本頁合計",
            "累計",
            "數量合計",
            "金額合計",
            "總金額",
            "TOTAL",
            "SUBTOTAL",
            "GRAND TOTAL"
        ]


        def is_total_row(*values):

            row_text = " ".join(
                str(v).strip().upper()
                for v in values
                if pd.notna(v)
            )

            row_text = (
                row_text
                .replace("\u3000", "")
                .replace("\xa0", "")
                .replace(" ", "")
            )

            return any(
                keyword
                .upper()
                .replace(" ", "")
                in row_text
                for keyword in TOTAL_KEYWORDS
            )


        def unique_only_map(
            df,
            key_col,
            val_col,
            normalize=lambda s: s,
            group_col=None
        ):

            if group_col:

                if (
                    isinstance(group_col, str)
                    and group_col in df.columns
                ):

                    tmp = df[
                        [
                            key_col,
                            val_col,
                            group_col
                        ]
                    ].dropna().copy()

                    tmp["key"] = (
                        tmp[key_col]
                        .astype(str)
                        .map(normalize)
                        + "|"
                        + tmp[group_col]
                        .astype(str)
                        .str.replace(
                            r"\.0$",
                            "",
                            regex=True
                        )
                    )

                else:

                    tmp = df[
                        [
                            key_col,
                            val_col
                        ]
                    ].dropna().copy()

                    tmp["key"] = (
                        tmp[key_col]
                        .astype(str)
                        .map(normalize)
                        + "|"
                        + str(group_col)
                    )

            else:

                tmp = df[
                    [
                        key_col,
                        val_col
                    ]
                ].dropna().copy()

                tmp["key"] = (
                    tmp[key_col]
                    .astype(str)
                    .map(normalize)
                )

            tmp["val"] = (
                tmp[val_col]
                .astype(str)
                .str.strip()
            )

            tmp = tmp.drop_duplicates(
                subset="key",
                keep="first"
            )

            return dict(
                zip(
                    tmp["key"],
                    tmp["val"]
                )
            )


        # ========================================================
        # Read files
        # ========================================================

        raw_eng = pick_engine(
            raw_data_file
        )

        map_eng = pick_engine(
            mapping_file
        )

        raw_bytes, _ = to_buffer(
            raw_data_file
        )

        map_bytes, _ = to_buffer(
            mapping_file
        )


        # ========================================================
        # 1) Parse all sheets
        # ========================================================

        xls = excel_file_safe(
            raw_bytes,
            engine=raw_eng
        )

        sheets = xls.sheet_names


        def parse_sheet(
            sheet_name
        ):

            df = read_excel_safe(
                raw_bytes,
                sheet_name=sheet_name,
                header=None,
                engine=raw_eng
            )

            if df.empty:
                return pd.DataFrame()

            recs = []

            current_prod_code = ""
            current_prod_name = ""


            for r in range(
                len(df)
            ):

                c0 = (
                    df.iat[r, 0]
                    if df.shape[1] > 0
                    else None
                )

                c1 = (
                    df.iat[r, 1]
                    if df.shape[1] > 1
                    else None
                )

                c2 = (
                    df.iat[r, 2]
                    if df.shape[1] > 2
                    else None
                )

                c3 = (
                    df.iat[r, 3]
                    if df.shape[1] > 3
                    else None
                )

                c5 = (
                    df.iat[r, 5]
                    if df.shape[1] > 5
                    else None
                )


                s0 = (
                    str(c0).strip()
                    if pd.notna(c0)
                    else ""
                )


                # ----------------------------------------------------
                # Product header
                # ----------------------------------------------------

                if s0.startswith(
                    "產品編號"
                ):

                    current_prod_code = (
                        norm_sku(c1)
                        if pd.notna(c1)
                        else ""
                    )

                    current_prod_name = (
                        str(c3).strip()
                        if pd.notna(c3)
                        else ""
                    )

                    current_prod_name = (
                        current_prod_name
                        .lstrip("[【")
                        .rstrip("]】")
                        .strip()
                    )

                    continue


                # ----------------------------------------------------
                # Remove subtotal / total rows
                # ----------------------------------------------------

                if is_total_row(
                    c0,
                    c1,
                    c2,
                    c3
                ):
                    continue


                # ----------------------------------------------------
                # Transaction row must begin with Minguo date
                # ----------------------------------------------------

                if not re.fullmatch(
                    r"\d{2,3}/\d{1,2}/\d{1,2}",
                    s0
                ):
                    continue


                if not current_prod_code:
                    continue


                date_ymd = (
                    minguo_to_ymd(
                        s0
                    )
                )

                doc_no = (
                    str(c1).strip()
                    if pd.notna(c1)
                    else ""
                )

                cust_ext = (
                    str(c2).strip()
                    if pd.notna(c2)
                    else ""
                )

                cust_name = (
                    str(c3).strip()
                    if pd.notna(c3)
                    else ""
                )


                # Must have actual customer
                if (
                    not cust_ext
                    and not cust_name
                ):
                    continue


                qty = pd.to_numeric(
                    c5,
                    errors="coerce"
                )


                if (
                    pd.isna(qty)
                    or qty == 0
                ):
                    continue


                # ----------------------------------------------------
                # Return logic
                # ----------------------------------------------------

                is_return = any(
                    keyword in doc_no
                    for keyword in [
                        "退",
                        "銷退",
                        "退貨",
                        "退回"
                    ]
                )

                quantity = (
                    -abs(int(float(qty)))
                    if is_return
                    else int(float(qty))
                )


                recs.append({

                    "Date":
                        date_ymd,

                    "CustomerCode_ext":
                        cust_ext,

                    "CustomerName":
                        cust_name,

                    "ProductCode":
                        current_prod_code,

                    "ProductName":
                        current_prod_name,

                    "Quantity":
                        quantity,

                    "DocNo":
                        doc_no,

                    "Sheet":
                        sheet_name
                })


            return pd.DataFrame(
                recs
            )


        parts = []
        parse_log = []


        for sheet in sheets:

            try:

                part = parse_sheet(
                    sheet
                )

                if not part.empty:
                    parts.append(
                        part
                    )

                parse_log.append(
                    f"{sheet}: {len(part)} rows"
                )

            except Exception as e:

                parse_log.append(
                    f"{sheet}: ERROR → {e}"
                )


        if not parts:

            st.error(
                "No valid rows found in any sheet.\n\n"
                "Parse summary:\n"
                + "\n".join(parse_log)
            )

            st.stop()


        raw_extracted = pd.concat(
            parts,
            ignore_index=True
        )


        # ========================================================
        # 2) Mapping
        # ========================================================

        cust_map = read_excel_safe(
            map_bytes,
            sheet_name="Customer Mapping",
            dtype=str,
            header=0,
            engine=map_eng
        )

        sku_map = read_excel_safe(
            map_bytes,
            sheet_name="SKU Mapping",
            dtype=str,
            header=0,
            engine=map_eng
        )


        cust_map.columns = (
            cust_map.columns
            .map(
                lambda x:
                str(x).strip()
            )
        )

        sku_map.columns = (
            sku_map.columns
            .map(
                lambda x:
                str(x).strip()
            )
        )


        cust_map[
            "ASI_CRM_Mapping_Cust_No__c"
        ] = normalize_key(
            cust_map[
                "ASI_CRM_Mapping_Cust_No__c"
            ]
        )

        sku_map[
            "ASI_CRM_Mapping_Cust_Code__c"
        ] = normalize_key(
            sku_map[
                "ASI_CRM_Mapping_Cust_Code__c"
            ]
        )


        cust_f = cust_map[
            normalize_key(
                cust_map[
                    "ASI_CRM_Mapping_Cust_No__c"
                ]
            ) == "30030021"
        ].copy()


        sku_f = sku_map[
            normalize_key(
                sku_map[
                    "ASI_CRM_Mapping_Cust_Code__c"
                ]
            ) == "30030021"
        ].copy()


        m_cust_f = unique_only_map(
            cust_f,
            "ASI_CRM_Offtake_Customer_No__c",
            "ASI_CRM_JDE_Cust_No_Formula__c",
            norm_code,
            group_col="30030021"
        )


        m_cust_g = unique_only_map(
            cust_map,
            "ASI_CRM_Offtake_Customer_No__c",
            "ASI_CRM_JDE_Cust_No_Formula__c",
            norm_code,
            group_col="ASI_CRM_Mapping_Cust_No__c"
        )


        m_sku_f = unique_only_map(
            sku_f,
            "ASI_CRM_Offtake_Product__c",
            "ASI_CRM_SKU_Code__c",
            norm_sku,
            group_col="30030021"
        )


        m_sku_g = unique_only_map(
            sku_map,
            "ASI_CRM_Offtake_Product__c",
            "ASI_CRM_SKU_Code__c",
            norm_sku,
            group_col="ASI_CRM_Mapping_Cust_Code__c"
        )


        df_m = (
            raw_extracted
            .copy()
        )


        df_m[
            "CustomerCode_norm"
        ] = (
            df_m[
                "CustomerCode_ext"
            ]
            .map(
                norm_code
            )
        )


        df_m[
            "CustomerCode"
        ] = (

            (
                df_m[
                    "CustomerCode_norm"
                ]
                + "|30030021"
            )
            .map(
                m_cust_f
            )
            .fillna(
                df_m[
                    "CustomerCode_norm"
                ]
                .map(
                    m_cust_g
                )
            )
            .fillna("")
        )


        df_m[
            "ProductCode_norm"
        ] = (
            df_m[
                "ProductCode"
            ]
            .map(
                norm_sku
            )
        )


        df_m[
            "PRT_Product_Code"
        ] = (

            (
                df_m[
                    "ProductCode_norm"
                ]
                + "|30030021"
            )
            .map(
                m_sku_f
            )
            .fillna(
                df_m[
                    "ProductCode_norm"
                ]
                .map(
                    m_sku_g
                )
            )
            .fillna("")
        )


        # ========================================================
        # 3) Final
        # ========================================================

        final = pd.DataFrame({

            "Type":
                "INV",

            "Action":
                "U",

            "GroupCode":
                "30030021",

            "GroupName":
                "合歡 ON",

            "CustomerCode":
                df_m[
                    "CustomerCode"
                ],

            "CustomerName":
                df_m[
                    "CustomerName"
                ],

            "Date":
                df_m[
                    "Date"
                ],

            "PRT_Product_Code":
                df_m[
                    "PRT_Product_Code"
                ],

            "ProductCode":
                df_m[
                    "ProductCode_norm"
                ],

            "ProductName":
                df_m[
                    "ProductName"
                ],

            "Quantity":
                df_m[
                    "Quantity"
                ].astype(int)
        })


        final = protect_unmapped_values(
            final
        )


        final = (
            final
            .groupby(
                [
                    "Type",
                    "Action",
                    "GroupCode",
                    "GroupName",
                    "CustomerCode",
                    "CustomerName",
                    "Date",
                    "PRT_Product_Code",
                    "ProductCode",
                    "ProductName"
                ],
                as_index=False,
                dropna=False
            )["Quantity"]
            .sum()
            .sort_values(
                [
                    "Date",
                    "ProductCode",
                    "CustomerName"
                ]
            )
            .reset_index(
                drop=True
            )
        )


        # ========================================================
        # Preview
        # ========================================================

        st.write(
            "✅ Processed Data Preview (first 20 rows):"
        )

        show_mapping_preview(
            final,
            max_rows=20
        )


        with st.expander(
            "🔎 Parse & Mapping Summary"
        ):

            unmapped_cust = int(
                (
                    final[
                        "CustomerCode"
                    ] == ""
                ).sum()
            )

            unmapped_sku = int(
                (
                    final[
                        "PRT_Product_Code"
                    ] == ""
                ).sum()
            )

            st.code(
                "\n".join(
                    parse_log
                )
            )

            st.write(
                f"Total rows: {len(final)} | "
                f"Unmapped customers: {unmapped_cust} | "
                f"Unmapped SKUs: {unmapped_sku}"
            )


        # ========================================================
        # Export
        # ========================================================

        export_cols = [
            "Type",
            "Action",
            "GroupCode",
            "GroupName",
            "CustomerCode",
            "CustomerName",
            "Date",
            "PRT_Product_Code",
            "ProductCode",
            "ProductName",
            "Quantity"
        ]


        out_name = (
            "30030021_合歡ON_transformation.xlsx"
        )


        final[
            export_cols
        ].to_excel(
            out_name,
            index=False,
            header=False
        )


        with open(
            out_name,
            "rb"
        ) as f:

            st.download_button(
                "📥 Download Processed File",
                f,
                file_name=out_name
            )
elif transformation_choice == "30030083 東瀛":
    import re
    import pandas as pd
    import streamlit as st
    from io import BytesIO

    # ---- Uploaders (allow .xls / .xlsx)
    raw_data_file = st.file_uploader("Upload Raw Sales Data (.xls/.xlsx)", type=["xls", "xlsx"], key="dongying_raw")
    mapping_file  = st.file_uploader("Upload Mapping File (.xls/.xlsx)",  type=["xls", "xlsx"], key="dongying_map")

    if raw_data_file is not None and mapping_file is not None:
        # ---------------- Engine helpers (robust for xls/xlsx & weird filenames) ----------------
        def pick_engine(uploaded):
            name = (uploaded.name or "").lower()
            if name.endswith(".xlsx") or ".xlsx" in name:
                return "openpyxl"   # force openpyxl for any .xlsx (even names like .xls.xlsx)
            if name.endswith(".xls"):
                return "xlrd"
            return None  # let pandas choose

        def to_buffer(uploaded_file):
            data = uploaded_file.read()
            return data, BytesIO(data)  # (bytes, reusable buffer)

        def read_excel_safe(buf_bytes, sheet_name=0, header=None, engine=None, **kwargs):
            # try chosen engine
            try:
                return pd.read_excel(BytesIO(buf_bytes), sheet_name=sheet_name, header=header, engine=engine, **kwargs)
            except Exception:
                # try without engine (let pandas decide)
                try:
                    return pd.read_excel(BytesIO(buf_bytes), sheet_name=sheet_name, header=header, **kwargs)
                except Exception:
                    # last fallback: alternate engine
                    alt = "openpyxl" if engine == "xlrd" else "xlrd"
                    return pd.read_excel(BytesIO(buf_bytes), sheet_name=sheet_name, header=header, engine=alt, **kwargs)

        def excel_file_safe(buf_bytes, engine=None):
            try:
                return pd.ExcelFile(BytesIO(buf_bytes), engine=engine)
            except Exception:
                try:
                    return pd.ExcelFile(BytesIO(buf_bytes))  # let pandas decide
                except Exception:
                    alt = "openpyxl" if engine == "xlrd" else "xlrd"
                    return pd.ExcelFile(BytesIO(buf_bytes), engine=alt)

        raw_eng = pick_engine(raw_data_file)
        map_eng = pick_engine(mapping_file)
        raw_bytes, _ = to_buffer(raw_data_file)
        map_bytes, _  = to_buffer(mapping_file)

        # ---------------- Utilities ----------------
        def minguo_to_ymd(s: object) -> str:
            """Convert Minguo date '114/07/24' → '20250724'. Return '' if not match."""
            if pd.isna(s):
                return ""
            s = str(s).strip()
            m = re.match(r"^(\d{3})/(\d{2})/(\d{2})$", s)
            if not m:
                return ""
            y = int(m.group(1)) + 1911
            return f"{y:04d}{int(m.group(2)):02d}{int(m.group(3)):02d}"

        def unique_only_map(df, key_col, val_col, normalize=lambda s: s):
            """Build key->val map taking the first value for each key."""
            tmp = df[[key_col, val_col]].dropna().copy()
            tmp["key"] = tmp[key_col].astype(str).map(normalize)
            tmp["val"] = tmp[val_col].astype(str).str.strip()
            tmp = tmp.drop_duplicates(subset="key", keep="first")
            return dict(zip(tmp["key"], tmp["val"]))


        norm_code = lambda s: str(s).strip().upper().replace(" ", "").replace(".0", "")
        norm_sku  = lambda s: str(s).strip().upper()

        # ---------------- 1) Parse all sheets ----------------
        xls = excel_file_safe(raw_bytes, engine=raw_eng)
        sheets = xls.sheet_names

        def parse_sheet(sheet_name: str) -> pd.DataFrame:
            df = read_excel_safe(raw_bytes, sheet_name=sheet_name, header=None, engine=raw_eng)
            if df.empty:
                return pd.DataFrame()

            recs = []
            current_code = ""
            current_name = ""

            for r in range(len(df)):
                s0 = str(df.iat[r, 0]).strip() if (df.shape[1] > 0 and pd.notna(df.iat[r, 0])) else ""

                # Product header: e.g. "貨品編號:D0530-0  貨品名稱:格蘭利威12年-盒裝"
                if s0.startswith("貨品編號"):
                    m = re.search(r"貨品編號[:：]\s*([A-Za-z0-9\-]+)\s+(?:貨品名稱[:：])?\s*(.+)", s0)
                    if m:
                        current_code = m.group(1).strip().upper()
                        current_name = m.group(2).strip()
                    else:
                        # fallback if only code present on line
                        current_code = s0.split("貨品編號")[-1].lstrip(":：").strip().upper()
                        current_name = ""
                    continue

                # Detail rows: col2 is Minguo date "114/07/24"
                if df.shape[1] > 4:
                    date_cell = df.iat[r, 2]
                    date_str = str(date_cell).strip() if pd.notna(date_cell) else ""
                    if re.match(r"^\d{3}/\d{2}/\d{2}$", date_str):
                        cust_code = str(df.iat[r, 0]).strip() if pd.notna(df.iat[r, 0]) else ""
                        cust_name = str(df.iat[r, 1]).strip() if pd.notna(df.iat[r, 1]) else ""
                        # skip headers/subtotals
                        if cust_code in ("小計", "總計", "客戶編號", "") or cust_name in ("客戶名稱", ""):
                            continue

                        doc_no = str(df.iat[r, 3]).strip() if pd.notna(df.iat[r, 3]) else ""
                        qty = pd.to_numeric(df.iat[r, 4], errors="coerce")

                        if current_code and cust_name and pd.notna(qty) and qty != 0:
                            ymd = minguo_to_ymd(date_str)
                            is_return = any(mark in doc_no for mark in ("退", "銷退", "退回", "退貨"))
                            q = -abs(int(qty)) if is_return else int(qty)

                            recs.append({
                                "Date": ymd,
                                "CustomerCode_ext": cust_code,
                                "CustomerName": cust_name,
                                "ProductCode": current_code,
                                "ProductName": current_name,
                                "Quantity": q,
                                "DocNo": doc_no,
                                "Sheet": sheet_name
                            })
            return pd.DataFrame(recs)

        parts, parse_log = [], []
        for s in sheets:
            try:
                p = parse_sheet(s)
                if not p.empty:
                    parts.append(p)
                parse_log.append(f"{s}: {len(p)} rows")
            except Exception as e:
                parse_log.append(f"{s}: ERROR → {e}")

        if not parts:
            st.error("No valid rows found in any sheet.\n\nParse summary:\n" + "\n".join(parse_log))
            st.stop()

        raw_extracted = pd.concat(parts, ignore_index=True)

        # ---------------- 2) Mappings (unique-only; prefer 30030083, then global) ----------------
        cust_map = read_excel_safe(map_bytes, sheet_name="Customer Mapping", dtype=str, header=0, engine=map_eng)
        sku_map  = read_excel_safe(map_bytes, sheet_name="SKU Mapping",    dtype=str, header=0, engine=map_eng)

        # trim column labels
        cust_map.columns = cust_map.columns.map(lambda x: str(x).strip())
        sku_map.columns  = sku_map.columns.map(lambda x: str(x).strip())

        cust_map["ASI_CRM_Mapping_Cust_No__c"] = normalize_key(cust_map["ASI_CRM_Mapping_Cust_No__c"])
        sku_map["ASI_CRM_Mapping_Cust_Code__c"] = normalize_key(sku_map["ASI_CRM_Mapping_Cust_Code__c"])

        cust_f = cust_map[normalize_key(cust_map["ASI_CRM_Mapping_Cust_No__c"]) == "30030083"].copy()
        sku_f  = sku_map[normalize_key(sku_map["ASI_CRM_Mapping_Cust_Code__c"]) == "30030083"].copy()

        m_cust_f = unique_only_map(cust_f,  "ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", norm_code)
        m_cust_g = unique_only_map(cust_map,"ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", norm_code)
        m_sku_f  = unique_only_map(sku_f,   "ASI_CRM_Offtake_Product__c",     "ASI_CRM_SKU_Code__c",            norm_sku)
        m_sku_g  = unique_only_map(sku_map, "ASI_CRM_Offtake_Product__c",     "ASI_CRM_SKU_Code__c",            norm_sku)

        df_m = raw_extracted.copy()
        df_m["CustomerCode_norm"] = df_m["CustomerCode_ext"].map(norm_code)
        df_m["CustomerCode"] = df_m["CustomerCode_norm"].map(m_cust_f).fillna(
                                df_m["CustomerCode_norm"].map(m_cust_g)
                              ).fillna("")  # leave blank if unmapped (non-forced)

        df_m["ProductCode_norm"] = df_m["ProductCode"].map(norm_sku)
        df_m["PRT_Product_Code"] = df_m["ProductCode_norm"].map(m_sku_f).fillna(
                                    df_m["ProductCode_norm"].map(m_sku_g)
                                  ).fillna("")

        # ---------------- 3) Assemble final + aggregate (keep DocNo to avoid merging invoices) ----------------
        final = pd.DataFrame({
            "Type": "INV",
            "Action": "U",
            "GroupCode": "30030083",
            "GroupName": "東瀛",
            "CustomerCode": df_m["CustomerCode"],
            "CustomerName": df_m["CustomerName"],
            "Date": df_m["Date"],
            "PRT_Product_Code": df_m["PRT_Product_Code"],
            "ProductCode": df_m["ProductCode_norm"],
            "ProductName": df_m["ProductName"],
            "Quantity": df_m["Quantity"].astype(int),
            "DocNo": df_m["DocNo"],
            "Sheet": df_m["Sheet"]
        })

        final = protect_unmapped_values(final)
        final = final.groupby(
            ["Type","Action","GroupCode","GroupName",
             "CustomerCode","CustomerName","Date",
             "PRT_Product_Code","ProductCode","ProductName","DocNo","Sheet"],
            as_index=False,
            dropna=False
        )["Quantity"].sum().sort_values(["Date","ProductCode","CustomerName","DocNo"]).reset_index(drop=True)

        # ---------------- UI ----------------
        st.write("✅ Processed Data Preview (first 20 rows):")
        show_mapping_preview(final, max_rows=20)

        with st.expander("🔎 Parse & Mapping Summary"):
            unmapped_cust = int((final["CustomerCode"] == "").sum())
            unmapped_sku  = int((final["PRT_Product_Code"] == "").sum())
            st.code("\n".join(parse_log))
            st.write(f"Total rows: {len(final)} | Unmapped customers: {unmapped_cust} | Unmapped SKUs: {unmapped_sku}")

        # ---------------- Download (no headers, no index). Exclude DocNo/Sheet per your standard. ----------------
        export_cols = ["Type","Action","GroupCode","GroupName",
                       "CustomerCode","CustomerName","Date",
                       "PRT_Product_Code","ProductCode","ProductName","Quantity"]
        out_name = "30030083_東瀛_transformation.xlsx"
        final[export_cols].to_excel(out_name, index=False, header=False)
        with open(out_name, "rb") as f:
            st.download_button("📥 Download Processed File", f, file_name=out_name)

elif transformation_choice == "30030084 華恩":
    import re
    import pandas as pd
    import streamlit as st
    from io import BytesIO

    # ---- Uploaders (allow .xls / .xlsx)
    raw_data_file = st.file_uploader("Upload Raw Sales Data (.xls/.xlsx)", type=["xls", "xlsx"], key="huaen_raw")
    mapping_file  = st.file_uploader("Upload Mapping File (.xls/.xlsx)",  type=["xls", "xlsx"], key="huaen_map")

    if raw_data_file is not None and mapping_file is not None:
        # ---------------- Engine helpers (robust for xls/xlsx & weird filenames) ----------------
        def pick_engine(uploaded):
            name = (uploaded.name or "").lower()
            if name.endswith(".xlsx") or ".xlsx" in name:
                return "openpyxl"   # force openpyxl for any .xlsx (even names like .xls.xlsx)
            if name.endswith(".xls"):
                return "xlrd"
            return None  # let pandas choose

        def to_buffer(uploaded_file):
            data = uploaded_file.read()
            return data, BytesIO(data)  # (bytes, reusable buffer)

        def read_excel_safe(buf_bytes, sheet_name=0, header=None, engine=None, **kwargs):
            # try chosen engine
            try:
                return pd.read_excel(BytesIO(buf_bytes), sheet_name=sheet_name, header=header, engine=engine, **kwargs)
            except Exception:
                # try without engine (let pandas decide)
                try:
                    return pd.read_excel(BytesIO(buf_bytes), sheet_name=sheet_name, header=header, **kwargs)
                except Exception:
                    # last fallback: alternate engine
                    alt = "openpyxl" if engine == "xlrd" else "xlrd"
                    return pd.read_excel(BytesIO(buf_bytes), sheet_name=sheet_name, header=header, engine=alt, **kwargs)

        def excel_file_safe(buf_bytes, engine=None):
            try:
                return pd.ExcelFile(BytesIO(buf_bytes), engine=engine)
            except Exception:
                try:
                    return pd.ExcelFile(BytesIO(buf_bytes))  # let pandas decide
                except Exception:
                    alt = "openpyxl" if engine == "xlrd" else "xlrd"
                    return pd.ExcelFile(BytesIO(buf_bytes), engine=alt)

        raw_eng = pick_engine(raw_data_file)
        map_eng = pick_engine(mapping_file)
        raw_bytes, _ = to_buffer(raw_data_file)
        map_bytes, _  = to_buffer(mapping_file)

        # ---------------- Helpers ----------------
        def parse_date_range(s):
            # "統計日期：2025/06/23至2025/06/30" -> end date "20250630"
            s = "" if s is None else str(s)
            m = re.search(r'(\d{4})/(\d{2})/(\d{2})\s*至\s*(\d{4})/(\d{2})/(\d{2})', s)
            if m:
                y2, m2, d2 = int(m.group(4)), int(m.group(5)), int(m.group(6))
                return f"{y2:04d}{m2:02d}{d2:02d}"
            return ""

        def unique_only_map(df, key_col, val_col, normalize=lambda s: s):
            """Build key->val map taking the first value for each key."""
            tmp = df[[key_col, val_col]].dropna().copy()
            tmp["key"] = tmp[key_col].astype(str).map(normalize)
            tmp["val"] = tmp[val_col].astype(str).str.strip()
            tmp = tmp.drop_duplicates(subset="key", keep="first")
            return dict(zip(tmp["key"], tmp["val"]))


        norm_code = lambda s: str(s).strip().upper().replace(" ", "").replace(".0", "")
        norm_sku  = lambda s: str(s).strip().upper()

        # ---------------- 1) Parse raw ("銷售") ----------------
        xls = excel_file_safe(raw_bytes, engine=raw_eng)
        sheet_name = "銷售" if "銷售" in xls.sheet_names else xls.sheet_names[0]
        df = read_excel_safe(raw_bytes, sheet_name=sheet_name, header=None, engine=raw_eng)

        # Pass 1: collect blocks of customers per product (with end date)
        blocks = []  # {"date": ymd, "product_code": code, "customers": [(ext_code, name), ...]}
        i = 0
        while i < len(df):
            cell0 = df.iloc[i, 0] if 0 in df.columns else None
            if "統計日期" in (str(cell0) if pd.notna(cell0) else ""):
                date_ymd = parse_date_range(cell0)
                # find "客戶名稱" row
                j = i + 1
                while j < len(df) and str(df.iloc[j, 0]).strip() != "客戶名稱":
                    j += 1
                if j >= len(df):
                    i += 1
                    continue
                # from j+1 downward: rows with customer code/name + product code in col5
                k = j + 1
                customers = []
                product_code = ""
                while k < len(df):
                    ccode = str(df.iloc[k, 0]).strip() if pd.notna(df.iloc[k, 0]) else ""
                    cname = str(df.iloc[k, 1]).strip() if pd.notna(df.iloc[k, 1]) else ""
                    pcode = str(df.iloc[k, 5]).strip() if (df.shape[1] > 5 and pd.notna(df.iloc[k, 5])) else ""
                    if ccode and cname and pcode and ccode != "客戶名稱":
                        if not product_code:
                            product_code = pcode.upper()
                        customers.append((ccode, cname))
                        k += 1
                        continue
                    # stop on blank separator
                    if (not ccode and not cname):
                        break
                    k += 1
                if product_code and customers:
                    blocks.append({"date": date_ymd, "product_code": product_code, "customers": customers})
                i = k
                continue
            i += 1

        # Pass 2: for each "品名規格 ... 銷量" section, collect (name, qty) rows in order
        qty_sections = []  # list of list[(product_name, qty)]
        i = 0
        while i < len(df):
            row = df.iloc[i]
            found = False
            for c in range(df.shape[1]):
                if str(row[c]).strip() == "品名規格":
                    # quantity often located c+4 columns to the right (observed: name at col6, qty at col10)
                    qty_col = c + 4 if (c + 4) < df.shape[1] else df.shape[1] - 1
                    names_qty = []
                    r = i + 1
                    while r < len(df):
                        name = str(df.iat[r, c]).strip() if pd.notna(df.iat[r, c]) else ""
                        # stop at subtotal/blank
                        if not name:
                            break
                        # next column might contain "合計 :" marker
                        next_cell = str(df.iat[r, c + 1]).strip() if (c + 1) < df.shape[1] and pd.notna(df.iat[r, c + 1]) else ""
                        if "合計" in next_cell:
                            break
                        qty = pd.to_numeric(df.iat[r, qty_col] if (qty_col) < df.shape[1] else None, errors="coerce")
                        if pd.notna(qty):
                            names_qty.append((name, int(qty)))
                        r += 1
                    if names_qty:
                        qty_sections.append(names_qty)
                    i = r
                    found = True
                    break
            if not found:
                i += 1

        # Pair blocks with quantity sections by order; zip customers with names_qty
        records = []
        pair_count = min(len(blocks), len(qty_sections))
        for idx in range(pair_count):
            blk = blocks[idx]
            pairs = qty_sections[idx]
            customers = blk["customers"]
            for (cust_code, cust_name), (pname, qty) in zip(customers, pairs):
                records.append({
                    "Date": blk["date"],
                    "CustomerCode_ext": cust_code,
                    "CustomerName": cust_name,
                    "ProductCode": blk["product_code"],
                    "ProductName": pname,
                    "Quantity": int(qty),
                    "DocNo": "",
                    "Sheet": sheet_name
                })

        raw_extracted = pd.DataFrame(records)
        if raw_extracted.empty:
            st.error("No detail rows parsed. Please verify the layout.")
            st.stop()

        # ---------------- 2) Mappings (unique-only; prefer 30030084, then global; leave blank if unmapped) ----------------
        cust_map = read_excel_safe(map_bytes, sheet_name="Customer Mapping", dtype=str, header=0, engine=map_eng)
        sku_map  = read_excel_safe(map_bytes, sheet_name="SKU Mapping",    dtype=str, header=0, engine=map_eng)
        cust_map.columns = cust_map.columns.map(lambda x: str(x).strip())
        sku_map.columns  = sku_map.columns.map(lambda x: str(x).strip())

        cust_map["ASI_CRM_Mapping_Cust_No__c"] = normalize_key(cust_map["ASI_CRM_Mapping_Cust_No__c"])
        sku_map["ASI_CRM_Mapping_Cust_Code__c"] = normalize_key(sku_map["ASI_CRM_Mapping_Cust_Code__c"])

        cust_f = cust_map[normalize_key(cust_map["ASI_CRM_Mapping_Cust_No__c"]) == "30030084"].copy()
        sku_f  = sku_map[normalize_key(sku_map["ASI_CRM_Mapping_Cust_Code__c"]) == "30030084"].copy()

        m_cust_f = unique_only_map(cust_f,  "ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", norm_code)
        m_cust_g = unique_only_map(cust_map,"ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", norm_code)
        m_sku_f  = unique_only_map(sku_f,   "ASI_CRM_Offtake_Product__c",     "ASI_CRM_SKU_Code__c",            norm_sku)
        m_sku_g  = unique_only_map(sku_map, "ASI_CRM_Offtake_Product__c",     "ASI_CRM_SKU_Code__c",            norm_sku)

        df_m = raw_extracted.copy()
        df_m["CustomerCode_norm"] = df_m["CustomerCode_ext"].map(norm_code)
        df_m["CustomerCode"] = df_m["CustomerCode_norm"].map(m_cust_f).fillna(
                                df_m["CustomerCode_norm"].map(m_cust_g)
                              ).fillna("")  # leave blank if unmapped (non-forced)
        df_m["ProductCode_norm"] = df_m["ProductCode"].map(norm_sku)
        df_m["PRT_Product_Code"] = df_m["ProductCode_norm"].map(m_sku_f).fillna(
                                    df_m["ProductCode_norm"].map(m_sku_g)
                                  ).fillna("")

        # ---------------- 3) Assemble final + aggregate duplicates ----------------
        final = pd.DataFrame({
            "Type": "INV",
            "Action": "U",
            "GroupCode": "30030084",
            "GroupName": "華恩",
            "Customer Code": df_m["CustomerCode"],
            "Customer Name": df_m["CustomerName"],
            "Date": df_m["Date"],
            "PRT Product Code": df_m["PRT_Product_Code"],
            "Product Code": df_m["ProductCode_norm"],
            "Product Name": df_m["ProductName"],
            "Number of Bottles": df_m["Quantity"].astype(int),
        })

        final = protect_unmapped_values(final)
        final = final.groupby(
            ["Type","Action","GroupCode","GroupName",
             "Customer Code","Customer Name","Date",
             "PRT Product Code","Product Code","Product Name"],
            as_index=False,
            dropna=False
        )["Number of Bottles"].sum().sort_values(["Date","Product Code","Customer Name"]).reset_index(drop=True)

        # ---------------- UI ----------------
        st.write("✅ Processed Data Preview (first 20 rows):")
        show_mapping_preview(final, max_rows=20)

        with st.expander("🔎 Parse & Mapping Summary"):
            unmapped_cust = int((final["Customer Code"] == "").sum())
            unmapped_sku  = int((final["PRT Product Code"] == "").sum())
            st.write(f"Total rows: {len(final)} | Unmapped customers: {unmapped_cust} | Unmapped SKUs: {unmapped_sku}")
            st.caption("Customers are paired to quantities in order within each product block (left list ↔ right ‘品名規格/銷量’ section).")

        # ---------------- Download (no headers, no index) ----------------
        export_cols = ["Type","Action","GroupCode","GroupName",
                       "Customer Code","Customer Name","Date",
                       "PRT Product Code","Product Code","Product Name","Number of Bottles"]
        out_name = "30030084_華恩_transformation.xlsx"
        final[export_cols].to_excel(out_name, index=False, header=False)
        with open(out_name, "rb") as f:
            st.download_button("📥 Download Processed File", f, file_name=out_name)

elif transformation_choice == "30030106 明輝":
    import re
    import pandas as pd
    import streamlit as st
    from io import BytesIO

    # ---- Uploaders (allow .xls / .xlsx)
    raw_data_file = st.file_uploader("Upload Raw Sales Data (.xls/.xlsx)", type=["xls", "xlsx"], key="minghui_raw")
    mapping_file  = st.file_uploader("Upload Mapping File (.xls/.xlsx)",  type=["xls", "xlsx"], key="minghui_map")

    if raw_data_file is not None and mapping_file is not None:
        # ---------------- Engine helpers (robust for xls/xlsx & weird filenames) ----------------
        def pick_engine(uploaded):
            name = (uploaded.name or "").lower()
            if name.endswith(".xlsx") or ".xlsx" in name:
                return "openpyxl"   # force openpyxl for any .xlsx (even names like .xls.xlsx)
            if name.endswith(".xls"):
                return "xlrd"
            return None  # let pandas choose

        def to_buffer(uploaded_file):
            data = uploaded_file.read()
            return data, BytesIO(data)  # (bytes, reusable buffer)

        def read_excel_safe(buf_bytes, sheet_name=0, header=None, engine=None, **kwargs):
            # try chosen engine
            try:
                return pd.read_excel(BytesIO(buf_bytes), sheet_name=sheet_name, header=header, engine=engine, **kwargs)
            except Exception:
                # try without engine (let pandas decide)
                try:
                    return pd.read_excel(BytesIO(buf_bytes), sheet_name=sheet_name, header=header, **kwargs)
                except Exception:
                    # last fallback: alternate engine
                    alt = "openpyxl" if engine == "xlrd" else "xlrd"
                    return pd.read_excel(BytesIO(buf_bytes), sheet_name=sheet_name, header=header, engine=alt, **kwargs)

        def excel_file_safe(buf_bytes, engine=None):
            try:
                return pd.ExcelFile(BytesIO(buf_bytes), engine=engine)
            except Exception:
                try:
                    return pd.ExcelFile(BytesIO(buf_bytes))  # let pandas decide
                except Exception:
                    alt = "openpyxl" if engine == "xlrd" else "xlrd"
                    return pd.ExcelFile(BytesIO(buf_bytes), engine=alt)

        raw_eng = pick_engine(raw_data_file)
        map_eng = pick_engine(mapping_file)
        raw_bytes, _ = to_buffer(raw_data_file)
        map_bytes, _  = to_buffer(mapping_file)

        # ---------------- Utilities ----------------
        def minguo_to_ymd(s: object) -> str:
            """Convert Minguo date '114/07/01' → '20250701'. Return '' if not match."""
            if pd.isna(s):
                return ""
            s = str(s).strip()
            m = re.match(r"^(\d{3})/(\d{2})/(\d{2})$", s)
            if not m:
                return ""
            y = int(m.group(1)) + 1911
            return f"{y:04d}{int(m.group(2)):02d}{int(m.group(3)):02d}"

        def unique_only_map(df, key_col, val_col, normalize=lambda s: s):
            """Build key->val map taking the first value for each key."""
            tmp = df[[key_col, val_col]].dropna().copy()
            tmp["key"] = tmp[key_col].astype(str).map(normalize)
            tmp["val"] = tmp[val_col].astype(str).str.strip()
            tmp = tmp.drop_duplicates(subset="key", keep="first")
            return dict(zip(tmp["key"], tmp["val"]))


        norm_code = lambda s: str(s).strip().upper().replace(" ", "").replace(".0", "")
        norm_sku  = lambda s: str(s).strip().upper()

        # ---------------- 1) Parse raw (Sheet1) ----------------
        # Sheet1 columns (observed):
        # 0: 日期(民國) | 1: 客戶編號 | 2: 客戶簡稱 | 3: 單別 | 4: 產品編號 | 5: 名稱規格 | 6: 銷售數量 | 7: 贈送數量 | ...
        df = read_excel_safe(raw_bytes, sheet_name="Sheet1", header=None, engine=raw_eng)

        records = []
        for r in range(len(df)):
            date_cell = df.iat[r, 0] if df.shape[1] > 0 else None
            date_str = str(date_cell).strip() if pd.notna(date_cell) else ""
            if re.match(r"^\d{3}/\d{2}/\d{2}$", date_str):
                cust_ext = str(df.iat[r, 1]).strip() if pd.notna(df.iat[r, 1]) else ""
                cust_nm  = str(df.iat[r, 2]).strip() if pd.notna(df.iat[r, 2]) else ""
                prod_cd  = str(df.iat[r, 4]).strip().upper() if (df.shape[1] > 4 and pd.notna(df.iat[r, 4])) else ""
                prod_nm  = str(df.iat[r, 5]).strip() if (df.shape[1] > 5 and pd.notna(df.iat[r, 5])) else ""
                qty      = pd.to_numeric(df.iat[r, 6] if df.shape[1] > 6 else None, errors="coerce")

                if cust_nm and prod_cd and pd.notna(qty) and qty != 0:
                    records.append({
                        "Date": minguo_to_ymd(date_str),
                        "CustomerCode_ext": cust_ext,
                        "CustomerName": cust_nm,
                        "ProductCode": prod_cd,
                        "ProductName": prod_nm,
                        "Quantity": int(qty)
                    })

        raw_extracted = pd.DataFrame(records)
        if raw_extracted.empty:
            st.error("No valid rows parsed from the raw file.")
            st.stop()

        # ---------------- 2) Mappings (unique-only; prefer 30030106, then global; leave blank if unmapped) ----------------
        cust_map = read_excel_safe(map_bytes, sheet_name="Customer Mapping", dtype=str, header=0, engine=map_eng)
        sku_map  = read_excel_safe(map_bytes, sheet_name="SKU Mapping",    dtype=str, header=0, engine=map_eng)

        # trim column labels
        cust_map.columns = cust_map.columns.map(lambda x: str(x).strip())
        sku_map.columns  = sku_map.columns.map(lambda x: str(x).strip())

        cust_map["ASI_CRM_Mapping_Cust_No__c"] = normalize_key(cust_map["ASI_CRM_Mapping_Cust_No__c"])
        sku_map["ASI_CRM_Mapping_Cust_Code__c"] = normalize_key(sku_map["ASI_CRM_Mapping_Cust_Code__c"])

        cust_f = cust_map[normalize_key(cust_map["ASI_CRM_Mapping_Cust_No__c"]) == "30030106"].copy()
        sku_f  = sku_map[normalize_key(sku_map["ASI_CRM_Mapping_Cust_Code__c"]) == "30030106"].copy()

        m_cust_f = unique_only_map(cust_f,  "ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", norm_code)
        m_cust_g = unique_only_map(cust_map,"ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", norm_code)
        m_sku_f  = unique_only_map(sku_f,   "ASI_CRM_Offtake_Product__c",     "ASI_CRM_SKU_Code__c",            norm_sku)
        m_sku_g  = unique_only_map(sku_map, "ASI_CRM_Offtake_Product__c",     "ASI_CRM_SKU_Code__c",            norm_sku)

        df_m = raw_extracted.copy()
        df_m["CustomerCode_norm"] = df_m["CustomerCode_ext"].map(norm_code)
        df_m["CustomerCode"] = df_m["CustomerCode_norm"].map(m_cust_f).fillna(
                                df_m["CustomerCode_norm"].map(m_cust_g)
                              ).fillna("")  # leave blank if unmapped (non-forced)

        df_m["ProductCode_norm"] = df_m["ProductCode"].map(norm_sku)
        df_m["PRT_Product_Code"] = df_m["ProductCode_norm"].map(m_sku_f).fillna(
                                    df_m["ProductCode_norm"].map(m_sku_g)
                                  ).fillna("")

        # ---------------- 3) Assemble final + aggregate duplicates ----------------
        final = pd.DataFrame({
            "Type": "INV",
            "Action": "U",
            "GroupCode": "30030106",
            "GroupName": "明輝",
            "Customer Code": df_m["CustomerCode"],
            "Customer Name": df_m["CustomerName"],
            "Date": df_m["Date"],
            "PRT Product Code": df_m["PRT_Product_Code"],
            "Product Code": df_m["ProductCode_norm"],
            "Product Name": df_m["ProductName"],
            "Number of Bottles": df_m["Quantity"].astype(int),
        })

        final = protect_unmapped_values(final)
        final = final.groupby(
            ["Type","Action","GroupCode","GroupName",
             "Customer Code","Customer Name","Date",
             "PRT Product Code","Product Code","Product Name"],
            as_index=False,
            dropna=False
        )["Number of Bottles"].sum().sort_values(["Date","Product Code","Customer Name"]).reset_index(drop=True)

        # ---------------- UI ----------------
        st.write("✅ Processed Data Preview (first 20 rows):")
        show_mapping_preview(final, max_rows=20)

        with st.expander("🔎 Parse & Mapping Summary"):
            unmapped_cust = int((final["Customer Code"] == "").sum())
            unmapped_sku  = int((final["PRT Product Code"] == "").sum())
            st.write(f"Total rows: {len(final)} | Unmapped customers: {unmapped_cust} | Unmapped SKUs: {unmapped_sku}")

        # ---------------- Download (no headers, no index) ----------------
        export_cols = ["Type","Action","GroupCode","GroupName",
                       "Customer Code","Customer Name","Date",
                       "PRT Product Code","Product Code","Product Name","Number of Bottles"]
        out_name = "30030106_明輝_transformation.xlsx"
        final[export_cols].to_excel(out_name, index=False, header=False)
        with open(out_name, "rb") as f:
            st.download_button("📥 Download Processed File", f, file_name=out_name)

elif transformation_choice == "30010225 連大立":

    import re
    import pandas as pd
    import streamlit as st
    from io import BytesIO


    # ============================================================
    # Uploaders
    # ============================================================

    raw_data_file = st.file_uploader(
        "Upload Raw Sales Data (.xls/.xlsx)",
        type=["xls", "xlsx"],
        key="liandali_raw"
    )

    mapping_file = st.file_uploader(
        "Upload Mapping File (.xls/.xlsx)",
        type=["xls", "xlsx"],
        key="liandali_map"
    )


    if raw_data_file is not None and mapping_file is not None:

        # ========================================================
        # 0) Excel Helpers
        # ========================================================

        def pick_engine(uploaded):

            name = (uploaded.name or "").lower()

            if name.endswith(".xlsx") or ".xlsx" in name:
                return "openpyxl"

            if name.endswith(".xls"):
                return "xlrd"

            return None


        def to_buffer(uploaded_file):

            data = uploaded_file.read()

            return data, BytesIO(data)


        def read_excel_safe(
            buf_bytes,
            sheet_name=0,
            header=None,
            engine=None,
            **kwargs
        ):

            try:

                return pd.read_excel(
                    BytesIO(buf_bytes),
                    sheet_name=sheet_name,
                    header=header,
                    engine=engine,
                    **kwargs
                )

            except Exception:

                try:

                    return pd.read_excel(
                        BytesIO(buf_bytes),
                        sheet_name=sheet_name,
                        header=header,
                        **kwargs
                    )

                except Exception:

                    alt = (
                        "openpyxl"
                        if engine == "xlrd"
                        else "xlrd"
                    )

                    return pd.read_excel(
                        BytesIO(buf_bytes),
                        sheet_name=sheet_name,
                        header=header,
                        engine=alt,
                        **kwargs
                    )


        def excel_file_safe(
            buf_bytes,
            engine=None
        ):

            try:

                return pd.ExcelFile(
                    BytesIO(buf_bytes),
                    engine=engine
                )

            except Exception:

                try:

                    return pd.ExcelFile(
                        BytesIO(buf_bytes)
                    )

                except Exception:

                    alt = (
                        "openpyxl"
                        if engine == "xlrd"
                        else "xlrd"
                    )

                    return pd.ExcelFile(
                        BytesIO(buf_bytes),
                        engine=alt
                    )


        # ========================================================
        # 1) Load Files
        # ========================================================

        raw_eng = pick_engine(raw_data_file)
        map_eng = pick_engine(mapping_file)

        raw_bytes, _ = to_buffer(raw_data_file)
        map_bytes, _ = to_buffer(mapping_file)


        # ========================================================
        # 2) Select Sheet
        # ========================================================

        xls = excel_file_safe(
            raw_bytes,
            engine=raw_eng
        )

        sheet_name = None

        for sn in xls.sheet_names:

            if str(sn).strip() == "4":

                sheet_name = sn
                break


        if sheet_name is None:

            sheet_name = xls.sheet_names[0]


        df0 = read_excel_safe(
            raw_bytes,
            sheet_name=sheet_name,
            header=None,
            engine=raw_eng
        )


        # ========================================================
        # 3) Date
        #
        # 15/11/01 - 15/11/30
        #
        # = 民國115年
        # = 20261130
        # ========================================================

        def parse_end_date_from_banner(df):

            date_pattern = (
                r"(\d{2,3})/(\d{1,2})/(\d{1,2})"
                r"\s*-\s*"
                r"(\d{2,3})/(\d{1,2})/(\d{1,2})"
            )


            def convert_roc_year(year_text):

                year_text = str(
                    year_text
                ).strip()

                if not year_text.isdigit():
                    return None

                yy = int(
                    year_text
                )

                # 115 -> 2026
                if len(year_text) == 3:

                    return yy + 1911

                # 15 -> 115 -> 2026
                if len(year_text) == 2:

                    return yy + 100 + 1911

                return None


            for r in range(
                min(20, len(df))
            ):

                # -----------------------------------------------
                # Search individual cells
                # -----------------------------------------------

                for c in range(
                    min(8, df.shape[1])
                ):

                    txt = (
                        str(df.iat[r, c]).strip()
                        if pd.notna(df.iat[r, c])
                        else ""
                    )

                    m = re.search(
                        date_pattern,
                        txt
                    )

                    if m:

                        y2 = m.group(4)
                        mm2 = m.group(5)
                        dd2 = m.group(6)

                        year = convert_roc_year(
                            y2
                        )

                        if year:

                            return (
                                f"{year:04d}"
                                f"{int(mm2):02d}"
                                f"{int(dd2):02d}"
                            )


                # -----------------------------------------------
                # Search entire row
                # -----------------------------------------------

                joined = " ".join(

                    str(df.iat[r, c]).strip()

                    for c in range(
                        min(
                            df.shape[1],
                            8
                        )
                    )

                    if pd.notna(
                        df.iat[r, c]
                    )
                )


                m = re.search(
                    date_pattern,
                    joined
                )


                if m:

                    y2 = m.group(4)
                    mm2 = m.group(5)
                    dd2 = m.group(6)

                    year = convert_roc_year(
                        y2
                    )

                    if year:

                        return (
                            f"{year:04d}"
                            f"{int(mm2):02d}"
                            f"{int(dd2):02d}"
                        )


            return ""


        date_end = parse_end_date_from_banner(
            df0
        )


        # ========================================================
        # 4) Text Helper
        # ========================================================

        def clean_text(value):

            if pd.isna(value):
                return ""

            return (
                str(value)
                .replace("\u3000", " ")
                .replace("\xa0", " ")
                .strip()
            )


        # ========================================================
        # 5) Pack Size
        #
        # 700ML*12 -> 12
        # 700ML*6  -> 6
        # 750ML*12 -> 12
        #
        # Supports "*" and "＊" and "x"
        # ========================================================

        def parse_pack_size(spec):

            spec = clean_text(
                spec
            ).upper()

            if not spec:
                return None


            m = re.search(
                r"(?:\*|＊|X|×)\s*(\d+)",
                spec
            )


            if not m:
                return None


            try:

                pack_size = int(
                    m.group(1)
                )

                if pack_size <= 0:
                    return None

                return pack_size

            except Exception:

                return None


        # ========================================================
        # 6) Quantity Parser
        #
        # Quantity format:
        #
        # Cases / Loose Bottles
        #
        # Example:
        #
        # Spec = 700ML*12
        #
        # 0/6 -> 6 bottles
        # 1/0 -> 12 bottles
        # 1/3 -> 15 bottles
        #
        # ========================================================

        def parse_case_bottle_qty(
            value,
            pack_size
        ):

            value = clean_text(
                value
            )


            if not value:
                return None


            m = re.search(
                r"(-?\d+)\s*/\s*(-?\d+)",
                value
            )


            if not m:
                return None


            try:

                cases = int(
                    m.group(1)
                )

                loose = int(
                    m.group(2)
                )

            except Exception:

                return None


            if pack_size is None:

                return {
                    "cases": cases,
                    "loose": loose,
                    "pack_size": None,
                    "bottles": None
                }


            bottles = (
                cases * pack_size
                + loose
            )


            return {
                "cases": cases,
                "loose": loose,
                "pack_size": pack_size,
                "bottles": bottles
            }


        # ========================================================
        # 7) Parsing
        # ========================================================

        records = []

        reconciliation = []

        current_prod_code = ""
        current_prod_name = ""

        current_pack_size = None
        current_spec = ""

        # Current 商品小計 block
        block_calculated_bottles = 0
        block_customer_count = 0

        # Current Product total
        product_calculated_bottles = 0


        for r in range(
            len(df0)
        ):

            # ----------------------------------------------------
            # Read first 11 columns
            # ----------------------------------------------------

            cells = []

            for c in range(11):

                if (
                    c < df0.shape[1]
                    and pd.notna(
                        df0.iat[r, c]
                    )
                ):

                    cells.append(
                        clean_text(
                            df0.iat[r, c]
                        )
                    )

                else:

                    cells.append("")


            c0 = cells[0]
            c1 = cells[1]
            c2 = cells[2]
            c3 = cells[3]
            c4 = cells[4]
            c5 = cells[5]
            c6 = cells[6]
            c7 = cells[7]
            c8 = cells[8]
            c9 = cells[9]
            c10 = cells[10]


            # ----------------------------------------------------
            # Entire row text
            # ----------------------------------------------------

            row_text = "".join(
                cells
            )

            row_text_clean = (
                row_text
                .replace(" ", "")
                .replace("\u3000", "")
                .replace("\xa0", "")
                .upper()
            )


            # ====================================================
            # A) Product Header
            #
            # Example:
            #
            # 1120042 | 12Y CHIVAS REGAL | 保-0.7L | 700ML*12 ...
            #
            # ====================================================

            is_product_header = (
                bool(
                    re.fullmatch(
                        r"\d{6,}",
                        c0
                    )
                )
                and bool(c1)
            )


            if is_product_header:

                # -----------------------------------------------
                # Reset product context
                # -----------------------------------------------

                current_prod_code = (
                    c0.strip()
                )

                current_prod_name = (
                    c1.strip()
                )

                product_calculated_bottles = 0

                block_calculated_bottles = 0
                block_customer_count = 0


            # ====================================================
            # B) Detect Specification / Pack Size
            #
            # Usually c3:
            #
            # 700ML*12
            # 700ML*6
            #
            # But scan first few columns for safety.
            # ====================================================

            detected_spec = ""

            detected_pack_size = None


            for spec_candidate in [
                c2,
                c3,
                c4
            ]:

                candidate_pack = (
                    parse_pack_size(
                        spec_candidate
                    )
                )

                if candidate_pack:

                    detected_spec = (
                        spec_candidate
                    )

                    detected_pack_size = (
                        candidate_pack
                    )

                    break


            if detected_pack_size:

                # -----------------------------------------------
                # New specification block
                # -----------------------------------------------

                if (
                    current_spec
                    and detected_spec != current_spec
                ):

                    block_calculated_bottles = 0
                    block_customer_count = 0


                current_spec = (
                    detected_spec
                )

                current_pack_size = (
                    detected_pack_size
                )


            # ====================================================
            # C) 商品小計
            #
            # Example:
            #
            # 商品 | 小 | 計 | 客戶數: | 3 | 0/8
            #
            # Do NOT output.
            #
            # Use it for reconciliation.
            # ====================================================

            if (
                "商品小計" in row_text_clean
                or "小計" in row_text_clean
            ):

                subtotal_qty_text = ""


                # -----------------------------------------------
                # Find quantity pair in the row
                # -----------------------------------------------

                for value in reversed(
                    cells
                ):

                    if re.search(
                        r"-?\d+\s*/\s*-?\d+",
                        value
                    ):

                        subtotal_qty_text = value
                        break


                subtotal_parsed = (
                    parse_case_bottle_qty(
                        subtotal_qty_text,
                        current_pack_size
                    )
                )


                if (
                    subtotal_parsed
                    and subtotal_parsed[
                        "bottles"
                    ] is not None
                ):

                    reported_subtotal = (
                        subtotal_parsed[
                            "bottles"
                        ]
                    )


                    difference = (
                        block_calculated_bottles
                        - reported_subtotal
                    )


                    reconciliation.append({

                        "Level":
                            "BLOCK",

                        "ProductCode":
                            current_prod_code,

                        "ProductName":
                            current_prod_name,

                        "Spec":
                            current_spec,

                        "PackSize":
                            current_pack_size,

                        "CalculatedBottles":
                            block_calculated_bottles,

                        "ReportedBottles":
                            reported_subtotal,

                        "Difference":
                            difference,

                        "CustomerRows":
                            block_customer_count,

                        "Status":
                            (
                                "OK"
                                if difference == 0
                                else "CHECK"
                            )
                    })


                # -----------------------------------------------
                # Reset block
                # -----------------------------------------------

                block_calculated_bottles = 0
                block_customer_count = 0

                continue


            # ====================================================
            # D) Grand / Product Total
            #
            # Supports:
            #
            # 合計 | 21
            #
            # OR a row where everything is blank except:
            #
            # 21
            #
            # ====================================================

            pure_total_value = None


            # -----------------------------------------------
            # Explicit 合計 row
            # -----------------------------------------------

            if (
                "合計" in row_text_clean
                or "總計" in row_text_clean
            ):

                for value in reversed(
                    cells
                ):

                    if re.fullmatch(
                        r"-?\d+(?:\.0+)?",
                        value
                    ):

                        pure_total_value = int(
                            float(value)
                        )

                        break


            # -----------------------------------------------
            # Bare total row:
            #
            # all descriptive columns blank
            # final qty = 21
            # -----------------------------------------------

            descriptive_text = "".join(
                cells[:9]
            ).strip()


            if (
                pure_total_value is None
                and not descriptive_text
            ):

                for value in reversed(
                    cells[9:]
                ):

                    if re.fullmatch(
                        r"-?\d+(?:\.0+)?",
                        value
                    ):

                        pure_total_value = int(
                            float(value)
                        )

                        break


            if (
                pure_total_value is not None
                and current_prod_code
            ):

                difference = (
                    product_calculated_bottles
                    - pure_total_value
                )


                reconciliation.append({

                    "Level":
                        "PRODUCT",

                    "ProductCode":
                        current_prod_code,

                    "ProductName":
                        current_prod_name,

                    "Spec":
                        "ALL",

                    "PackSize":
                        "",

                    "CalculatedBottles":
                        product_calculated_bottles,

                    "ReportedBottles":
                        pure_total_value,

                    "Difference":
                        difference,

                    "CustomerRows":
                        "",

                    "Status":
                        (
                            "OK"
                            if difference == 0
                            else "CHECK"
                        )
                })


                continue


            # ====================================================
            # E) Skip other total / footer rows
            # ====================================================

            if (
                "總計" in row_text_clean
                or "GRANDTOTAL" in row_text_clean
                or "SUBTOTAL" in row_text_clean
                or "TOTAL" in row_text_clean
            ):

                continue


            # ====================================================
            # F) Customer Transaction
            #
            # Current structure:
            #
            # c7 = Customer Code
            # c8 = Customer Name
            # c9 = Quantity
            #
            # ====================================================

            if (
                c7
                and c8
                and "/" in c9
            ):

                if not current_prod_code:
                    continue


                qty_info = (
                    parse_case_bottle_qty(
                        c9,
                        current_pack_size
                    )
                )


                # -----------------------------------------------
                # Cannot calculate because spec unavailable
                # -----------------------------------------------

                if (
                    qty_info is None
                    or qty_info[
                        "bottles"
                    ] is None
                ):

                    reconciliation.append({

                        "Level":
                            "ROW",

                        "ProductCode":
                            current_prod_code,

                        "ProductName":
                            current_prod_name,

                        "Spec":
                            current_spec,

                        "PackSize":
                            current_pack_size,

                        "CalculatedBottles":
                            "",

                        "ReportedBottles":
                            c9,

                        "Difference":
                            "",

                        "CustomerRows":
                            c7,

                        "Status":
                            "NO PACK SIZE"
                    })

                    continue


                bottles = int(
                    qty_info[
                        "bottles"
                    ]
                )


                if bottles == 0:
                    continue


                records.append({

                    "CustomerCode_ext":
                        c7,

                    "CustomerName":
                        c8,

                    "Date":
                        date_end,

                    "ProductCode":
                        current_prod_code,

                    "ProductName":
                        current_prod_name,

                    "Spec":
                        current_spec,

                    "PackSize":
                        current_pack_size,

                    "CaseQty":
                        qty_info[
                            "cases"
                        ],

                    "LooseBottleQty":
                        qty_info[
                            "loose"
                        ],

                    "RawQuantity":
                        c9,

                    "Quantity":
                        bottles
                })


                block_calculated_bottles += (
                    bottles
                )

                product_calculated_bottles += (
                    bottles
                )

                block_customer_count += 1


        # ========================================================
        # 8) Parsed Transactions
        # ========================================================

        raw_df = pd.DataFrame(
            records
        )


        if raw_df.empty:

            st.error(
                "No transactional rows parsed from the raw file."
            )

            st.stop()


        # ========================================================
        # 9) Reconciliation DataFrame
        # ========================================================

        reconciliation_df = pd.DataFrame(
            reconciliation
        )


        # ========================================================
        # 10) Raw Preview
        # ========================================================

        with st.expander(
            "🔎 Raw Parsed Data"
        ):

            st.write(
                f"Detected Date: {date_end}"
            )

            st.write(
                f"Parsed Rows: {len(raw_df):,}"
            )

            st.dataframe(
                raw_df,
                use_container_width=True,
                hide_index=True
            )


        # ========================================================
        # 11) Reconciliation Preview
        # ========================================================

        st.subheader(
            "🧮 Quantity Reconciliation"
        )


        if reconciliation_df.empty:

            st.info(
                "No subtotal / total rows detected."
            )

        else:

            st.dataframe(
                reconciliation_df,
                use_container_width=True,
                hide_index=True
            )


            reconciliation_issues = (
                reconciliation_df[
                    reconciliation_df[
                        "Status"
                    ].ne("OK")
                ]
                .copy()
            )


            if reconciliation_issues.empty:

                st.success(
                    "✅ All detected subtotals / totals match."
                )

            else:

                st.warning(
                    f"⚠️ "
                    f"{len(reconciliation_issues):,} "
                    f"reconciliation issue(s) found."
                )

                st.dataframe(
                    reconciliation_issues,
                    use_container_width=True,
                    hide_index=True
                )


        # ========================================================
        # 12) Mapping
        # ========================================================

        cust_map = read_excel_safe(
            map_bytes,
            sheet_name="Customer Mapping",
            dtype=str,
            header=0,
            engine=map_eng
        )


        sku_map = read_excel_safe(
            map_bytes,
            sheet_name="SKU Mapping",
            dtype=str,
            header=0,
            engine=map_eng
        )


        cust_map.columns = (
            cust_map.columns
            .map(
                lambda x:
                str(x).strip()
            )
        )


        sku_map.columns = (
            sku_map.columns
            .map(
                lambda x:
                str(x).strip()
            )
        )


        group_code = "30010225"
        group_name = "連大立"


        cust_map[
            "ASI_CRM_Mapping_Cust_No__c"
        ] = (

            cust_map[
                "ASI_CRM_Mapping_Cust_No__c"
            ]

            .astype(str)

            .str.strip()

            .str.replace(
                r"\.0$",
                "",
                regex=True
            )
        )


        sku_map[
            "ASI_CRM_Mapping_Cust_Code__c"
        ] = (

            sku_map[
                "ASI_CRM_Mapping_Cust_Code__c"
            ]

            .astype(str)

            .str.strip()

            .str.replace(
                r"\.0$",
                "",
                regex=True
            )
        )


        cust_f = cust_map[
            cust_map[
                "ASI_CRM_Mapping_Cust_No__c"
            ]
            == group_code
        ].copy()


        sku_f = sku_map[
            sku_map[
                "ASI_CRM_Mapping_Cust_Code__c"
            ]
            == group_code
        ].copy()


        # ========================================================
        # 13) Unique Mapping
        # ========================================================

        def unique_only_map(
            dfm,
            key_col,
            val_col,
            normalize=lambda s: s
        ):

            tmp = (
                dfm[
                    [
                        key_col,
                        val_col
                    ]
                ]
                .dropna()
                .copy()
            )


            tmp["key"] = (
                tmp[
                    key_col
                ]
                .astype(str)
                .map(
                    normalize
                )
            )


            tmp["val"] = (
                tmp[
                    val_col
                ]
                .astype(str)
                .str.strip()
            )


            counts = (
                tmp
                .groupby(
                    "key"
                )["val"]
                .nunique()
                .reset_index(
                    name="n"
                )
            )


            uniq = set(
                counts[
                    counts["n"] == 1
                ]["key"]
            )


            tmp = (
                tmp[
                    tmp["key"]
                    .isin(
                        uniq
                    )
                ]
                .drop_duplicates(
                    subset="key",
                    keep="first"
                )
            )


            return dict(
                zip(
                    tmp["key"],
                    tmp["val"]
                )
            )


        # ========================================================
        # 14) Normalize
        # ========================================================

        def norm_code(value):

            return (
                str(value)
                .strip()
                .upper()
                .replace(" ", "")
                .replace(".0", "")
            )


        def norm_sku(value):

            return (
                str(value)
                .strip()
                .upper()
            )


        # ========================================================
        # 15) Mapping Dictionaries
        # ========================================================

        m_cust_f = unique_only_map(
            cust_f,
            "ASI_CRM_Offtake_Customer_No__c",
            "ASI_CRM_JDE_Cust_No_Formula__c",
            norm_code
        )


        m_cust_g = unique_only_map(
            cust_map,
            "ASI_CRM_Offtake_Customer_No__c",
            "ASI_CRM_JDE_Cust_No_Formula__c",
            norm_code
        )


        m_sku_f = unique_only_map(
            sku_f,
            "ASI_CRM_Offtake_Product__c",
            "ASI_CRM_SKU_Code__c",
            norm_sku
        )


        m_sku_g = unique_only_map(
            sku_map,
            "ASI_CRM_Offtake_Product__c",
            "ASI_CRM_SKU_Code__c",
            norm_sku
        )


        # ========================================================
        # 16) Apply Mapping
        # ========================================================

        df1 = raw_df.copy()


        df1[
            "CustomerCode_norm"
        ] = (
            df1[
                "CustomerCode_ext"
            ]
            .map(
                norm_code
            )
        )


        df1[
            "Customer Code"
        ] = (

            df1[
                "CustomerCode_norm"
            ]

            .map(
                m_cust_f
            )

            .fillna(
                df1[
                    "CustomerCode_norm"
                ]
                .map(
                    m_cust_g
                )
            )

            .fillna("")
        )


        df1[
            "ProductCode_norm"
        ] = (
            df1[
                "ProductCode"
            ]
            .map(
                norm_sku
            )
        )


        df1[
            "PRT Product Code"
        ] = (

            df1[
                "ProductCode_norm"
            ]

            .map(
                m_sku_f
            )

            .fillna(
                df1[
                    "ProductCode_norm"
                ]
                .map(
                    m_sku_g
                )
            )

            .fillna("")
        )


        # ========================================================
        # 17) Final Output
        # ========================================================

        final = pd.DataFrame({

            "Type":
                "INV",

            "Action":
                "U",

            "GroupCode":
                group_code,

            "GroupName":
                group_name,

            "Customer Code":
                df1[
                    "Customer Code"
                ],

            "Customer Name":
                df1[
                    "CustomerName"
                ],

            "Date":
                df1[
                    "Date"
                ],

            "PRT Product Code":
                df1[
                    "PRT Product Code"
                ],

            "Product Code":
                df1[
                    "ProductCode_norm"
                ],

            "Product Name":
                df1[
                    "ProductName"
                ],

            "Number of Bottles":
                df1[
                    "Quantity"
                ].astype(int)
        })


        final = protect_unmapped_values(
            final
        )


        # ========================================================
        # 18) Aggregate
        # ========================================================

        final = (

            final

            .groupby(

                [
                    "Type",
                    "Action",
                    "GroupCode",
                    "GroupName",
                    "Customer Code",
                    "Customer Name",
                    "Date",
                    "PRT Product Code",
                    "Product Code",
                    "Product Name"
                ],

                as_index=False,

                dropna=False
            )[
                "Number of Bottles"
            ]

            .sum()

            .sort_values(
                [
                    "Date",
                    "Product Code",
                    "Customer Name"
                ]
            )

            .reset_index(
                drop=True
            )
        )


        # ========================================================
        # 19) Mapping Preview
        # ========================================================

        st.write(
            "✅ Processed Data Preview (first 20 rows):"
        )


        show_mapping_preview(
            final,
            max_rows=20
        )


        # ========================================================
        # 20) Overall Control Check
        # ========================================================

        calculated_total = int(
            raw_df[
                "Quantity"
            ].sum()
        )


        st.subheader(
            "🛡️ Control Check"
        )


        col1, col2, col3 = st.columns(
            3
        )


        col1.metric(
            "Parsed Transaction Rows",
            f"{len(raw_df):,}"
        )


        col2.metric(
            "Calculated Bottles",
            f"{calculated_total:,}"
        )


        issue_count = (
            0
            if reconciliation_df.empty
            else int(
                reconciliation_df[
                    "Status"
                ]
                .ne("OK")
                .sum()
            )
        )


        col3.metric(
            "Reconciliation Issues",
            f"{issue_count:,}"
        )


        # ========================================================
        # 21) Export
        # ========================================================

        export_cols = [
            "Type",
            "Action",
            "GroupCode",
            "GroupName",
            "Customer Code",
            "Customer Name",
            "Date",
            "PRT Product Code",
            "Product Code",
            "Product Name",
            "Number of Bottles"
        ]


        out_name = (
            "30010225_連大立_transformation.xlsx"
        )


        final[
            export_cols
        ].to_excel(
            out_name,
            index=False,
            header=False
        )


        with open(
            out_name,
            "rb"
        ) as f:

            st.download_button(
                "📥 Download Processed File",
                f,
                file_name=out_name
            )

elif transformation_choice == "30020023 松勇ON":

    # ---- Uploaders (allow .xls / .xlsx) ----
    raw_data_file = st.file_uploader("Upload Raw Sales Data (.xls/.xlsx)", type=["xls", "xlsx"], key="songyong_raw")
    mapping_file  = st.file_uploader("Upload Mapping File (.xls/.xlsx)",  type=["xls", "xlsx"], key="songyong_map")

    if raw_data_file is not None and mapping_file is not None:
        from io import BytesIO
        
        def pick_engine(uploaded):
            name = (uploaded.name or "").lower()
            if name.endswith(".xlsx") or ".xlsx" in name:
                return "openpyxl"
            if name.endswith(".xls"):
                return "xlrd"
            return None

        def to_buffer(uploaded_file):
            data = uploaded_file.read()
            return data, BytesIO(data)

        def read_excel_safe(buf_bytes, sheet_name=0, header=None, engine=None, **kwargs):
            try:
                return pd.read_excel(BytesIO(buf_bytes), sheet_name=sheet_name, header=header, engine=engine, **kwargs)
            except Exception:
                try:
                    return pd.read_excel(BytesIO(buf_bytes), sheet_name=sheet_name, header=header, **kwargs)
                except Exception:
                    alt = "openpyxl" if engine == "xlrd" else "xlrd"
                    return pd.read_excel(BytesIO(buf_bytes), sheet_name=sheet_name, header=header, engine=alt, **kwargs)

        def excel_file_safe(buf_bytes, engine=None):
            try:
                return pd.ExcelFile(BytesIO(buf_bytes), engine=engine)
            except Exception:
                try:
                    return pd.ExcelFile(BytesIO(buf_bytes))
                except Exception:
                    alt = "openpyxl" if engine == "xlrd" else "xlrd"
                    return pd.ExcelFile(BytesIO(buf_bytes), engine=alt)

        raw_eng = pick_engine(raw_data_file)
        map_eng = pick_engine(mapping_file)
        raw_bytes, _ = to_buffer(raw_data_file)
        map_bytes, _  = to_buffer(mapping_file)

        xls = excel_file_safe(raw_bytes, engine=raw_eng)
        sheet_name = None
        for sn in xls.sheet_names:
            if str(sn).strip().lower() == "sheet4":
                sheet_name = sn
                break
        if sheet_name is None:
            sheet_name = xls.sheet_names[0]

        df0 = read_excel_safe(raw_bytes, sheet_name=sheet_name, header=None, engine=raw_eng)

        header_row = 1
        wanted = ("客戶代號", "品號", "銷售數量")
        found = False
        for i in range(min(8, len(df0))):
            row_vals = [str(x) if pd.notna(x) else "" for x in df0.iloc[i].tolist()]
            if all(any(w in cell for cell in row_vals) for w in wanted):
                header_row = i
                found = True
                break

        hdr = df0.iloc[header_row].tolist()
        df = df0.iloc[header_row + 1:].copy()
        df.columns = hdr

        rename = {
            "客戶代號": "CustomerCode_ext",
            "客戶名稱": "CustomerName",
            "品號":   "ProductCode",
            "品名":   "ProductName",
            "銷售數量": "Quantity",
        }
        df = df.rename(columns=rename)
        keep_cols = ["CustomerCode_ext","CustomerName","ProductCode","ProductName","Quantity"]
        df = df[[c for c in keep_cols if c in df.columns]].copy()

        def to_int(x):
            try:
                if pd.isna(x): return 0
                return int(float(str(x).strip()))
            except:
                return 0

        df["Quantity"] = df["Quantity"].apply(to_int)
        df = df[df["Quantity"] != 0].copy()

        norm_code = lambda s: str(s).strip().upper().replace(" ", "").replace(".0","")
        norm_sku  = lambda s: str(s).strip().upper()

        df["CustomerCode_norm"] = df["CustomerCode_ext"].map(norm_code)
        df["ProductCode_norm"]  = df["ProductCode"].map(norm_sku)

        cust_map = read_excel_safe(map_bytes, sheet_name="Customer Mapping", dtype=str, header=0, engine=map_eng)
        sku_map  = read_excel_safe(map_bytes, sheet_name="SKU Mapping",    dtype=str, header=0, engine=map_eng)

        cust_map.columns = cust_map.columns.map(str)
        sku_map.columns  = sku_map.columns.map(str)

        group_code = "30020023"
        group_name = "松勇ON"

        cust_map["ASI_CRM_Mapping_Cust_No__c"]   = cust_map["ASI_CRM_Mapping_Cust_No__c"].astype(str).str.replace(r"\.0$","", regex=True)
        sku_map["ASI_CRM_Mapping_Cust_Code__c"] = sku_map["ASI_CRM_Mapping_Cust_Code__c"].astype(str).str.replace(r"\.0$","", regex=True)

        cust_f = cust_map[cust_map["ASI_CRM_Mapping_Cust_No__c"] == group_code].copy()
        sku_f  = sku_map[ sku_map["ASI_CRM_Mapping_Cust_Code__c"] == group_code].copy()

        def unique_only_map(dfm, key_col, val_col, normalize=lambda s: s):
            tmp = dfm[[key_col, val_col]].dropna().copy()
            tmp["key"] = tmp[key_col].astype(str).map(normalize)
            tmp["val"] = tmp[val_col].astype(str).str.strip()
            counts = tmp.groupby("key")["val"].nunique().reset_index(name="n")
            uniq = set(counts[counts["n"] == 1]["key"])
            tmp = tmp[tmp["key"].isin(uniq)].drop_duplicates(subset="key", keep="first")
            return dict(zip(tmp["key"], tmp["val"]))

        m_cust_f = unique_only_map(cust_f,  "ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", norm_code)
        m_cust_g = unique_only_map(cust_map,"ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", norm_code)
        m_sku_f  = unique_only_map(sku_f,   "ASI_CRM_Offtake_Product__c",     "ASI_CRM_SKU_Code__c",            norm_sku)
        m_sku_g  = unique_only_map(sku_map, "ASI_CRM_Offtake_Product__c",     "ASI_CRM_SKU_Code__c",            norm_sku)

        df["Customer Code"] = df["CustomerCode_norm"].map(m_cust_f).fillna(
                                df["CustomerCode_norm"].map(m_cust_g)
                              ).fillna("")
        df["PRT Product Code"] = df["ProductCode_norm"].map(m_sku_f).fillna(
                                   df["ProductCode_norm"].map(m_sku_g)
                                 ).fillna("")

        final = pd.DataFrame({
            "Type": "INV",
            "Action": "U",
            "GroupCode": group_code,
            "GroupName": group_name,
            "Customer Code": df["Customer Code"],
            "Customer Name": df["CustomerName"],
            "Date": "",
            "PRT Product Code": df["PRT Product Code"],
            "Product Code": df["ProductCode_norm"],
            "Product Name": df["ProductName"],
            "Number of Bottles": df["Quantity"].astype(int),
        })

        final = protect_unmapped_values(final)
        final = final.groupby(
            ["Type","Action","GroupCode","GroupName",
             "Customer Code","Customer Name","Date",
             "PRT Product Code","Product Code","Product Name"],
            as_index=False,
            dropna=False
        )["Number of Bottles"].sum().sort_values(
            ["Product Code","Customer Name"]
        ).reset_index(drop=True)

        st.write("✅ Processed Data Preview (first 20 rows):")
        show_mapping_preview(final, max_rows=20)

        out_name = "30020023_松勇ON_transformation.xlsx"
        export_cols = ["Type","Action","GroupCode","GroupName",
                       "Customer Code","Customer Name","Date",
                       "PRT Product Code","Product Code","Product Name","Number of Bottles"]
        final[export_cols].to_excel(out_name, index=False, header=False)
        with open(out_name, "rb") as f:
            st.download_button("📥 Download Processed File", f, file_name=out_name)

elif transformation_choice == "30020177 富為MM(甲揚)":

    import re
    import pandas as pd
    import streamlit as st
    from io import BytesIO

    # ============================================================
    # Uploaders
    # ============================================================

    raw_data_file = st.file_uploader(
        "Upload Raw Sales Data (.xls/.xlsx)",
        type=["xls", "xlsx"],
        key="fu_wei_raw"
    )

    mapping_file = st.file_uploader(
        "Upload Mapping File (.xls/.xlsx)",
        type=["xls", "xlsx"],
        key="fu_wei_map"
    )


    if raw_data_file is not None and mapping_file is not None:

        # ========================================================
        # Helpers
        # ========================================================

        def pick_engine(uploaded):

            name = (uploaded.name or "").lower()

            if name.endswith(".xlsx") or ".xlsx" in name:
                return "openpyxl"

            if name.endswith(".xls"):
                return "xlrd"

            return None


        def to_buffer(uploaded_file):

            data = uploaded_file.read()

            return data, BytesIO(data)


        def read_excel_safe(
            buf_bytes,
            sheet_name=0,
            header=None,
            engine=None,
            **kwargs
        ):

            try:

                return pd.read_excel(
                    BytesIO(buf_bytes),
                    sheet_name=sheet_name,
                    header=header,
                    engine=engine,
                    **kwargs
                )

            except Exception:

                try:

                    return pd.read_excel(
                        BytesIO(buf_bytes),
                        sheet_name=sheet_name,
                        header=header,
                        **kwargs
                    )

                except Exception:

                    alt = (
                        "openpyxl"
                        if engine == "xlrd"
                        else "xlrd"
                    )

                    return pd.read_excel(
                        BytesIO(buf_bytes),
                        sheet_name=sheet_name,
                        header=header,
                        engine=alt,
                        **kwargs
                    )


        def excel_file_safe(
            buf_bytes,
            engine=None
        ):

            try:

                return pd.ExcelFile(
                    BytesIO(buf_bytes),
                    engine=engine
                )

            except Exception:

                try:

                    return pd.ExcelFile(
                        BytesIO(buf_bytes)
                    )

                except Exception:

                    alt = (
                        "openpyxl"
                        if engine == "xlrd"
                        else "xlrd"
                    )

                    return pd.ExcelFile(
                        BytesIO(buf_bytes),
                        engine=alt
                    )


        def norm_code(value):

            return (
                str(value)
                .strip()
                .upper()
                .replace(" ", "")
                .replace(".0", "")
            )


        def norm_sku(value):

            return (
                str(value)
                .strip()
                .upper()
            )


        # ========================================================
        # Summary / subtotal detector
        # ========================================================

        TOTAL_KEYWORDS = [
            "小計",
            "合計",
            "總計",
            "台幣合計",
            "本頁合計",
            "累計",
            "數量合計",
            "金額合計",
            "總金額",
            "TOTAL",
            "SUBTOTAL",
            "GRAND TOTAL"
        ]


        def is_total_row(*values):

            row_text = " ".join(
                str(v).strip().upper()
                for v in values
                if pd.notna(v)
            )

            row_text = (
                row_text
                .replace("\u3000", "")
                .replace("\xa0", "")
                .replace(" ", "")
            )

            return any(
                keyword
                .upper()
                .replace(" ", "")
                in row_text
                for keyword in TOTAL_KEYWORDS
            )


        def unique_only_map(
            dfm,
            key_col,
            val_col,
            normalize=lambda s: s
        ):

            tmp = dfm[
                [
                    key_col,
                    val_col
                ]
            ].dropna().copy()

            tmp["key"] = (
                tmp[key_col]
                .astype(str)
                .map(normalize)
            )

            tmp["val"] = (
                tmp[val_col]
                .astype(str)
                .str.strip()
            )

            counts = (
                tmp
                .groupby("key")["val"]
                .nunique()
                .reset_index(
                    name="n"
                )
            )

            uniq_keys = set(
                counts[
                    counts["n"] == 1
                ]["key"]
            )

            tmp = (
                tmp[
                    tmp["key"]
                    .isin(
                        uniq_keys
                    )
                ]
                .drop_duplicates(
                    subset="key",
                    keep="first"
                )
            )

            return dict(
                zip(
                    tmp["key"],
                    tmp["val"]
                )
            )


        # ========================================================
        # Read files
        # ========================================================

        raw_eng = pick_engine(
            raw_data_file
        )

        map_eng = pick_engine(
            mapping_file
        )

        raw_bytes, _ = to_buffer(
            raw_data_file
        )

        map_bytes, _ = to_buffer(
            mapping_file
        )


        # ========================================================
        # 1) Find target worksheet
        # ========================================================

        xls = excel_file_safe(
            raw_bytes,
            engine=raw_eng
        )


        sheet_name = None

        for sn in xls.sheet_names:

            if (
                str(sn).strip()
                == "大盤大 (02)"
            ):

                sheet_name = sn
                break


        if sheet_name is None:

            sheet_name = (
                xls.sheet_names[0]
            )


        # ========================================================
        # 2) Read raw sheet
        # ========================================================

        df0 = read_excel_safe(
            raw_bytes,
            sheet_name=sheet_name,
            header=None,
            engine=raw_eng
        )


        # ========================================================
        # 3) Find header row
        # ========================================================

        header_row = None


        for i in range(
            min(
                30,
                len(df0)
            )
        ):

            row_values = [

                str(x).strip()
                if pd.notna(x)
                else ""

                for x in
                df0.iloc[i].tolist()
            ]


            if (
                "單據日期" in row_values
                and "客戶編號" in row_values
                and "貨品編號" in row_values
                and "貨品名稱" in row_values
            ):

                header_row = i
                break


        if header_row is None:

            st.error(
                "❌ 找不到甲揚的欄位標題列。"
            )

            st.stop()


        # ========================================================
        # 4) Build dataframe from detected header
        # ========================================================

        header = (
            df0.iloc[
                header_row
            ]
            .tolist()
        )


        df = (
            df0
            .iloc[
                header_row + 1:
            ]
            .copy()
        )


        df.columns = header


        # ========================================================
        # 5) Rename standard fields
        # ========================================================

        rename = {

            "單據日期":
                "Date",

            "單據編號":
                "DocNo",

            "客戶編號":
                "CustomerCode_ext",

            "客戶名稱":
                "CustomerName",

            "客戶簡稱":
                "CustomerName",

            "貨品編號":
                "ProductCode",

            "貨品名稱":
                "ProductName",

            "單位":
                "Unit",

            "數量":
                "Quantity",

            "單價":
                "UnitPrice",

            "小計":
                "Subtotal",

            "總計金額":
                "Total",

            "附註":
                "Note"
        }


        df = df.rename(
            columns=rename
        )


        # ========================================================
        # 6) Validate required columns
        # ========================================================

        required_columns = [
            "Date",
            "CustomerCode_ext",
            "CustomerName",
            "ProductCode",
            "ProductName",
            "Quantity"
        ]


        missing_columns = [
            col
            for col in required_columns
            if col not in df.columns
        ]


        if missing_columns:

            st.error(
                "❌ Missing required columns: "
                + ", ".join(
                    missing_columns
                )
            )

            st.stop()


        # ========================================================
        # 7) Remove subtotal / total / invalid rows
        # ========================================================

        valid_rows = []


        for _, row in df.iterrows():

            date_value = row.get(
                "Date"
            )

            doc_no = row.get(
                "DocNo",
                ""
            )

            customer_code = row.get(
                "CustomerCode_ext",
                ""
            )

            customer_name = row.get(
                "CustomerName",
                ""
            )

            product_code = row.get(
                "ProductCode",
                ""
            )

            product_name = row.get(
                "ProductName",
                ""
            )

            quantity = row.get(
                "Quantity"
            )


            # ----------------------------------------------------
            # Skip subtotal / total rows
            # ----------------------------------------------------

            if is_total_row(
                date_value,
                doc_no,
                customer_code,
                customer_name,
                product_code,
                product_name
            ):
                continue


            # ----------------------------------------------------
            # Date must exist
            # ----------------------------------------------------

            if pd.isna(date_value):
                continue


            # ----------------------------------------------------
            # Customer must exist
            # ----------------------------------------------------

            customer_code_text = (
                str(customer_code).strip()
                if pd.notna(customer_code)
                else ""
            )

            customer_name_text = (
                str(customer_name).strip()
                if pd.notna(customer_name)
                else ""
            )


            if (
                not customer_code_text
                and not customer_name_text
            ):
                continue


            # ----------------------------------------------------
            # Product must exist
            # ----------------------------------------------------

            product_code_text = (
                str(product_code).strip()
                if pd.notna(product_code)
                else ""
            )

            product_name_text = (
                str(product_name).strip()
                if pd.notna(product_name)
                else ""
            )


            if not product_code_text:
                continue


            # ----------------------------------------------------
            # Quantity must be numeric and non-zero
            # ----------------------------------------------------

            qty = pd.to_numeric(
                quantity,
                errors="coerce"
            )


            if pd.isna(qty):
                continue


            if qty == 0:
                continue


            valid_rows.append({

                "Date":
                    date_value,

                "DocNo":
                    str(doc_no).strip()
                    if pd.notna(doc_no)
                    else "",

                "CustomerCode_ext":
                    customer_code_text,

                "CustomerName":
                    customer_name_text,

                "ProductCode":
                    product_code_text,

                "ProductName":
                    product_name_text,

                "Quantity":
                    int(float(qty))
            })


        if not valid_rows:

            st.error(
                "❌ No valid transaction rows found."
            )

            st.stop()


        df = pd.DataFrame(
            valid_rows
        )


        # ========================================================
        # 8) Date conversion
        # ========================================================

        def to_ymd(value):

            if pd.isna(value):
                return ""

            if isinstance(
                value,
                pd.Timestamp
            ):
                return value.strftime(
                    "%Y%m%d"
                )

            s = str(value).strip()


            match = re.fullmatch(
                r"(\d{2,4})[/-](\d{1,2})[/-](\d{1,2})",
                s
            )


            if match:

                year = int(
                    match.group(1)
                )

                month = int(
                    match.group(2)
                )

                day = int(
                    match.group(3)
                )


                if year < 1911:
                    year += 1911


                try:

                    return pd.Timestamp(
                        year=year,
                        month=month,
                        day=day
                    ).strftime(
                        "%Y%m%d"
                    )

                except Exception:
                    return ""


            try:

                dt = pd.to_datetime(
                    s,
                    errors="coerce"
                )

                if pd.notna(dt):

                    return dt.strftime(
                        "%Y%m%d"
                    )

            except Exception:
                pass


            return ""


        df["Date"] = (
            df["Date"]
            .apply(
                to_ymd
            )
        )


        # Remove invalid dates
        df = df[
            df["Date"] != ""
        ].copy()


        # ========================================================
        # 9) Return logic
        # ========================================================

        def signed_qty(row):

            qty = int(
                row["Quantity"]
            )

            doc = str(
                row.get(
                    "DocNo",
                    ""
                )
            )


            if any(
                keyword in doc
                for keyword in [
                    "退",
                    "銷退",
                    "退貨",
                    "退回"
                ]
            ):

                return -abs(
                    qty
                )


            return qty


        df["Quantity"] = (
            df.apply(
                signed_qty,
                axis=1
            )
        )


        # ========================================================
        # 10) Mapping files
        # ========================================================

        cust_map = read_excel_safe(
            map_bytes,
            sheet_name="Customer Mapping",
            dtype=str,
            header=0,
            engine=map_eng
        )


        sku_map = read_excel_safe(
            map_bytes,
            sheet_name="SKU Mapping",
            dtype=str,
            header=0,
            engine=map_eng
        )


        cust_map.columns = (
            cust_map.columns
            .map(
                lambda x:
                str(x).strip()
            )
        )

        sku_map.columns = (
            sku_map.columns
            .map(
                lambda x:
                str(x).strip()
            )
        )


        cust_map[
            "ASI_CRM_Mapping_Cust_No__c"
        ] = (
            cust_map[
                "ASI_CRM_Mapping_Cust_No__c"
            ]
            .astype(str)
            .str.replace(
                r"\.0$",
                "",
                regex=True
            )
        )


        sku_map[
            "ASI_CRM_Mapping_Cust_Code__c"
        ] = (
            sku_map[
                "ASI_CRM_Mapping_Cust_Code__c"
            ]
            .astype(str)
            .str.replace(
                r"\.0$",
                "",
                regex=True
            )
        )


        group_code = "30020177"
        group_name = "富為MM(甲揚)"


        cust_f = cust_map[
            cust_map[
                "ASI_CRM_Mapping_Cust_No__c"
            ]
            == group_code
        ].copy()


        sku_f = sku_map[
            sku_map[
                "ASI_CRM_Mapping_Cust_Code__c"
            ]
            == group_code
        ].copy()


        # ========================================================
        # 11) Mapping dictionaries
        # ========================================================

        m_cust_f = unique_only_map(
            cust_f,
            "ASI_CRM_Offtake_Customer_No__c",
            "ASI_CRM_JDE_Cust_No_Formula__c",
            norm_code
        )


        m_cust_g = unique_only_map(
            cust_map,
            "ASI_CRM_Offtake_Customer_No__c",
            "ASI_CRM_JDE_Cust_No_Formula__c",
            norm_code
        )


        m_sku_f = unique_only_map(
            sku_f,
            "ASI_CRM_Offtake_Product__c",
            "ASI_CRM_SKU_Code__c",
            norm_sku
        )


        m_sku_g = unique_only_map(
            sku_map,
            "ASI_CRM_Offtake_Product__c",
            "ASI_CRM_SKU_Code__c",
            norm_sku
        )


        # ========================================================
        # 12) Customer Mapping
        # ========================================================

        df[
            "CustomerCode_norm"
        ] = (
            df[
                "CustomerCode_ext"
            ]
            .map(
                norm_code
            )
        )


        df[
            "Customer Code"
        ] = (
            df[
                "CustomerCode_norm"
            ]
            .map(
                m_cust_f
            )
            .fillna(
                df[
                    "CustomerCode_norm"
                ]
                .map(
                    m_cust_g
                )
            )
            .fillna("")
        )


        # ========================================================
        # 13) SKU Mapping
        # ========================================================

        df[
            "ProductCode_norm"
        ] = (
            df[
                "ProductCode"
            ]
            .map(
                norm_sku
            )
        )


        df[
            "PRT Product Code"
        ] = (
            df[
                "ProductCode_norm"
            ]
            .map(
                m_sku_f
            )
            .fillna(
                df[
                    "ProductCode_norm"
                ]
                .map(
                    m_sku_g
                )
            )
            .fillna("")
        )


        # ========================================================
        # 14) Final output
        # ========================================================

        final = pd.DataFrame({

            "Type":
                "INV",

            "Action":
                "U",

            "GroupCode":
                group_code,

            "GroupName":
                group_name,

            "Customer Code":
                df[
                    "Customer Code"
                ],

            "Customer Name":
                df[
                    "CustomerName"
                ],

            "Date":
                df[
                    "Date"
                ],

            "PRT Product Code":
                df[
                    "PRT Product Code"
                ],

            "Product Code":
                df[
                    "ProductCode_norm"
                ],

            "Product Name":
                df[
                    "ProductName"
                ],

            "Number of Bottles":
                df[
                    "Quantity"
                ].astype(int)
        })


        # ========================================================
        # Preserve unmapped rows
        # ========================================================

        final = protect_unmapped_values(
            final
        )


        # ========================================================
        # 15) Aggregate
        # ========================================================

        final = (
            final
            .groupby(
                [
                    "Type",
                    "Action",
                    "GroupCode",
                    "GroupName",
                    "Customer Code",
                    "Customer Name",
                    "Date",
                    "PRT Product Code",
                    "Product Code",
                    "Product Name"
                ],
                as_index=False,
                dropna=False
            )[
                "Number of Bottles"
            ]
            .sum()
            .sort_values(
                [
                    "Date",
                    "Product Code",
                    "Customer Name"
                ]
            )
            .reset_index(
                drop=True
            )
        )


        # ========================================================
        # 16) Preview
        # ========================================================

        st.write(
            "✅ Processed Data Preview (first 20 rows):"
        )

        show_mapping_preview(
            final,
            max_rows=20
        )


        # ========================================================
        # 17) Export
        # ========================================================

        export_cols = [
            "Type",
            "Action",
            "GroupCode",
            "GroupName",
            "Customer Code",
            "Customer Name",
            "Date",
            "PRT Product Code",
            "Product Code",
            "Product Name",
            "Number of Bottles"
        ]


        out_name = (
            "30020177_富為MM(甲揚)_transformation.xlsx"
        )


        final[
            export_cols
        ].to_excel(
            out_name,
            index=False,
            header=False
        )


        with open(
            out_name,
            "rb"
        ) as f:

            st.download_button(
                "📥 Download Processed File",
                f,
                file_name=out_name
            )
elif transformation_choice == "30030010 信禕":

    raw_data_file = st.file_uploader("Upload Raw Sales Data (.xls/.xlsx)", type=["xls", "xlsx"], key="xinyi_raw")
    mapping_file  = st.file_uploader("Upload Mapping File (.xls/.xlsx)",  type=["xls", "xlsx"], key="xinyi_map")

    if raw_data_file is not None and mapping_file is not None:
        from io import BytesIO
        
        def pick_engine(uploaded):
            name = (uploaded.name or "").lower()
            if name.endswith(".xlsx") or ".xlsx" in name:
                return "openpyxl"
            if name.endswith(".xls"):
                return "xlrd"
            return None

        def to_buffer(uploaded_file):
            data = uploaded_file.read()
            return data, BytesIO(data)

        def read_excel_safe(buf_bytes, sheet_name=0, header=None, engine=None, **kwargs):
            try:
                return pd.read_excel(BytesIO(buf_bytes), sheet_name=sheet_name, header=header, engine=engine, **kwargs)
            except Exception:
                try:
                    return pd.read_excel(BytesIO(buf_bytes), sheet_name=sheet_name, header=header, **kwargs)
                except Exception:
                    alt = "openpyxl" if engine == "xlrd" else "xlrd"
                    return pd.read_excel(BytesIO(buf_bytes), sheet_name=sheet_name, header=header, engine=alt, **kwargs)

        def excel_file_safe(buf_bytes, engine=None):
            try:
                return pd.ExcelFile(BytesIO(buf_bytes), engine=engine)
            except Exception:
                try:
                    return pd.ExcelFile(BytesIO(buf_bytes))
                except Exception:
                    alt = "openpyxl" if engine == "xlrd" else "xlrd"
                    return pd.ExcelFile(BytesIO(buf_bytes), engine=alt)

        raw_eng = pick_engine(raw_data_file)
        map_eng = pick_engine(mapping_file)
        raw_bytes, _ = to_buffer(raw_data_file)
        map_bytes, _  = to_buffer(mapping_file)

        xls = excel_file_safe(raw_bytes, engine=raw_eng)
        sheet_name = None
        for sn in xls.sheet_names:
            if str(sn).strip().lower() == "page 1":
                sheet_name = sn
                break
        if sheet_name is None:
            sheet_name = xls.sheet_names[0]

        df0 = read_excel_safe(raw_bytes, sheet_name=sheet_name, header=None, engine=raw_eng)

        def minguo_to_ymd(s):
            s = "" if s is None else str(s).strip()
            m = re.match(r"^(\d{3})/(\d{2})/(\d{2})$", s)
            if not m:
                return ""
            y = int(m.group(1)) + 1911
            return f"{y:04d}{int(m.group(2)):02d}{int(m.group(3)):02d}"

        records = []
        current_prod_code = ""
        current_prod_name = ""

        for r in range(len(df0)):
            c0  = str(df0.iat[r, 0]).strip()  if pd.notna(df0.iat[r, 0]) else ""
            c2  = str(df0.iat[r, 2]).strip()  if pd.notna(df0.iat[r, 2]) else ""
            c4  = str(df0.iat[r, 4]).strip()  if pd.notna(df0.iat[r, 4]) else ""
            c7  = str(df0.iat[r, 7]).strip()  if pd.notna(df0.iat[r, 7]) else ""
            c9  = str(df0.iat[r, 9]).strip()  if pd.notna(df0.iat[r, 9]) else ""
            c10 = str(df0.iat[r, 10]).strip() if pd.notna(df0.iat[r,10]) else ""
            c13 = str(df0.iat[r, 13]).strip() if pd.notna(df0.iat[r,13]) else ""
            q15 = pd.to_numeric(df0.iat[r, 15], errors="coerce") if (df0.shape[1] > 15) else None

            if c0.startswith("產品編號:"):
                m = re.search(r"產品編號[:：]\s*([A-Za-z0-9\-]+)", c0)
                if m:
                    current_prod_code = m.group(1).strip().upper()
                if c9.startswith("品名規格"):
                    current_prod_name = re.sub(r"^品名規格[:：]\s*", "", c9).strip()
                continue

            if c9.startswith("品名規格"):
                current_prod_name = re.sub(r"^品名規格[:：]\s*", "", c9).strip()

            if c4 in ("銷貨（庫存）", "銷貨退回"):
                if pd.isna(q15):
                    continue
                qty = int(q15)
                if c4 == "銷貨退回":
                    qty = -abs(qty)

                records.append({
                    "Date": minguo_to_ymd(c2),
                    "CustomerCode_ext": c10,
                    "CustomerName": c13,
                    "ProductCode": current_prod_code,
                    "ProductName": current_prod_name,
                    "Quantity": qty,
                    "DocNo": c7
                })

        raw_df = pd.DataFrame(records)
        if raw_df.empty:
            st.error("No transactional rows parsed from the raw file.")
            st.stop()

        cust_map = read_excel_safe(map_bytes, sheet_name="Customer Mapping", dtype=str, header=0, engine=map_eng)
        sku_map  = read_excel_safe(map_bytes, sheet_name="SKU Mapping",    dtype=str, header=0, engine=map_eng)

        cust_map.columns = cust_map.columns.map(str)
        sku_map.columns  = sku_map.columns.map(str)
        cust_map["ASI_CRM_Mapping_Cust_No__c"]   = cust_map["ASI_CRM_Mapping_Cust_No__c"].astype(str).str.replace(r"\.0$", "", regex=True)
        sku_map["ASI_CRM_Mapping_Cust_Code__c"] = sku_map["ASI_CRM_Mapping_Cust_Code__c"].astype(str).str.replace(r"\.0$", "", regex=True)

        group_code = "30030010"
        group_name = "信禕"

        cust_f = cust_map[cust_map["ASI_CRM_Mapping_Cust_No__c"] == group_code].copy()
        sku_f  = sku_map[ sku_map["ASI_CRM_Mapping_Cust_Code__c"] == group_code].copy()

        def unique_only_map(dfm, key_col, val_col, normalize=lambda s: s):
            tmp = dfm[[key_col, val_col]].dropna().copy()
            tmp["key"] = tmp[key_col].astype(str).map(normalize)
            tmp["val"] = tmp[val_col].astype(str).str.strip()
            counts = tmp.groupby("key")["val"].nunique().reset_index(name="n")
            uniq = set(counts[counts["n"] == 1]["key"])
            tmp = tmp[tmp["key"].isin(uniq)].drop_duplicates(subset="key", keep="first")
            return dict(zip(tmp["key"], tmp["val"]))

        norm_code = lambda s: str(s).strip().upper().replace(" ", "").replace(".0", "")
        norm_sku  = lambda s: str(s).strip().upper()

        m_cust_f = unique_only_map(cust_f,  "ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", norm_code)
        m_cust_g = unique_only_map(cust_map,"ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", norm_code)
        m_sku_f  = unique_only_map(sku_f,   "ASI_CRM_Offtake_Product__c",     "ASI_CRM_SKU_Code__c",            norm_sku)
        m_sku_g  = unique_only_map(sku_map, "ASI_CRM_Offtake_Product__c",     "ASI_CRM_SKU_Code__c",            norm_sku)

        df_m = raw_df.copy()
        df_m["CustomerCode_norm"] = df_m["CustomerCode_ext"].map(norm_code)
        df_m["Customer Code"] = df_m["CustomerCode_norm"].map(m_cust_f).fillna(
                                   df_m["CustomerCode_norm"].map(m_cust_g)
                                ).fillna("")

        df_m["ProductCode_norm"] = df_m["ProductCode"].map(norm_sku)
        df_m["PRT Product Code"] = df_m["ProductCode_norm"].map(m_sku_f).fillna(
                                      df_m["ProductCode_norm"].map(m_sku_g)
                                   ).fillna("")

        final = pd.DataFrame({
            "Type": "INV",
            "Action": "U",
            "GroupCode": group_code,
            "GroupName": group_name,
            "Customer Code": df_m["Customer Code"],
            "Customer Name": df_m["CustomerName"],
            "Date": df_m["Date"],
            "PRT Product Code": df_m["PRT Product Code"],
            "Product Code": df_m["ProductCode_norm"],
            "Product Name": df_m["ProductName"],
            "Number of Bottles": df_m["Quantity"].astype(int),
            "Document Number": df_m["DocNo"]
        })

        final = protect_unmapped_values(final)
        final = final.groupby(
            ["Type","Action","GroupCode","GroupName",
             "Customer Code","Customer Name","Date",
             "PRT Product Code","Product Code","Product Name","Document Number"],
            as_index=False,
            dropna=False
        )["Number of Bottles"].sum().sort_values(
            ["Date","Product Code","Customer Name"]
        ).reset_index(drop=True)

        st.write("✅ Processed Data Preview (first 20 rows):")
        show_mapping_preview(final, max_rows=20)

        export_cols = ["Type","Action","GroupCode","GroupName",
                       "Customer Code","Customer Name","Date",
                       "PRT Product Code","Product Code","Product Name","Number of Bottles","Document Number"]
        out_name = "30030010_信禕_transformation.xlsx"
        final[export_cols].to_excel(out_name, index=False, header=False)
        with open(out_name, "rb") as f:
            st.download_button("📥 Download Processed File", f, file_name=out_name)

elif transformation_choice == "33010499 客尼亞客":

    import io

    raw_data_file = st.file_uploader(
        "Upload Raw Sales Data",
        type=["xlsx"],
        key="kenya_raw"
    )

    mapping_file = st.file_uploader(
        "Upload Mapping File",
        type=["xlsx"],
        key="kenya_mapping"
    )

    if raw_data_file is not None and mapping_file is not None:

        # ============================================================
        # 1) Read uploaded files into memory
        # ============================================================

        raw_bytes = raw_data_file.getvalue()
        mapping_bytes = mapping_file.getvalue()

        # ============================================================
        # 2) Helper - Minguo date -> YYYYMMDD
        # ============================================================

        def kenya_minguo_to_yyyymmdd(value):

            if pd.isna(value):
                return None

            value = str(value).strip()

            # Example: 115/09/01
            match = re.fullmatch(
                r"(\d{2,3})/(\d{1,2})/(\d{1,2})",
                value
            )

            if match:

                year = int(match.group(1))
                month = int(match.group(2))
                day = int(match.group(3))

                year += 1911

                return f"{year:04d}{month:02d}{day:02d}"

            # Fallback
            try:
                return pd.to_datetime(
                    value
                ).strftime("%Y%m%d")

            except Exception:
                return None


        # ============================================================
        # 3) Find valid sales sheet automatically
        # ============================================================

        xls = pd.ExcelFile(
            io.BytesIO(raw_bytes)
        )

        target_sheet = None
        df_raw = None

        for sheet in xls.sheet_names:

            temp = pd.read_excel(
                io.BytesIO(raw_bytes),
                sheet_name=sheet,
                header=None
            )

            if temp.empty:
                continue

            # Look for header row containing:
            # 貨單日期 / 客戶編號 / 客戶簡稱
            found_header = False

            for i in range(
                min(30, len(temp))
            ):

                row_values = (
                    temp.iloc[i]
                    .astype(str)
                    .str.strip()
                    .tolist()
                )

                if (
                    "貨單日期" in row_values
                    and "客戶編號" in row_values
                    and "客戶簡稱" in row_values
                ):
                    found_header = True
                    break

            if found_header:

                target_sheet = sheet
                df_raw = temp
                break


        if target_sheet is None:

            st.error(
                "❌ 找不到符合客尼亞客格式的工作表。"
            )

            st.write(
                "Workbook sheets:",
                xls.sheet_names
            )

            st.stop()


        st.success(
            f"✅ Detected sales sheet: {target_sheet}"
        )


        # ============================================================
        # 4) Find header row
        # ============================================================

        header_idx = None

        for i in range(
            min(30, len(df_raw))
        ):

            col0 = (
                str(df_raw.iat[i, 0]).strip()
                if df_raw.shape[1] > 0
                else ""
            )

            col1 = (
                str(df_raw.iat[i, 1]).strip()
                if df_raw.shape[1] > 1
                else ""
            )

            col2 = (
                str(df_raw.iat[i, 2]).strip()
                if df_raw.shape[1] > 2
                else ""
            )

            if (
                col0 == "貨單日期"
                and col1 == "客戶編號"
                and col2 == "客戶簡稱"
            ):

                header_idx = i
                break


        if header_idx is None:

            st.error(
                "❌ 無法找到欄位：貨單日期 / 客戶編號 / 客戶簡稱"
            )

            st.stop()


        # ============================================================
        # 5) Extract Product + Sales Transactions
        # ============================================================

        rows = []

        current_product_code = None
        current_product_name = None


        for r in range(
            header_idx + 1,
            len(df_raw)
        ):

            first_cell = (
                str(df_raw.iat[r, 0]).strip()
                if not pd.isna(
                    df_raw.iat[r, 0]
                )
                else ""
            )


            # --------------------------------------------------------
            # Product header row
            #
            # Example:
            # 貨品編號:PRGL13001  貨品名稱:格蘭利威13年40%(外盒)
            # --------------------------------------------------------

            if (
                "貨品編號" in first_cell
                and "貨品名稱" in first_cell
            ):

                product_code_match = re.search(
                    r"貨品編號\s*[:：]\s*([^\s]+)",
                    first_cell
                )

                product_name_match = re.search(
                    r"貨品名稱\s*[:：]\s*(.+)$",
                    first_cell
                )

                if product_code_match:

                    current_product_code = (
                        product_code_match
                        .group(1)
                        .strip()
                    )

                if product_name_match:

                    current_product_name = (
                        product_name_match
                        .group(1)
                        .strip()
                    )

                continue


            # --------------------------------------------------------
            # Skip subtotal / total rows
            # --------------------------------------------------------

            if first_cell in [
                "小計",
                "合計",
                "總計"
            ]:
                continue


            # --------------------------------------------------------
            # Only process actual transaction rows
            #
            # Example:
            # 115/09/01
            # --------------------------------------------------------

            if not re.fullmatch(
                r"\d{2,3}/\d{1,2}/\d{1,2}",
                first_cell
            ):
                continue


            # No product context -> skip
            if not current_product_code:
                continue


            # ========================================================
            # Raw columns
            # ========================================================

            date_value = df_raw.iat[r, 0]

            customer_code = (
                df_raw.iat[r, 1]
                if df_raw.shape[1] > 1
                else None
            )

            customer_name = (
                df_raw.iat[r, 2]
                if df_raw.shape[1] > 2
                else None
            )

            quantity = (
                df_raw.iat[r, 4]
                if df_raw.shape[1] > 4
                else None
            )


            # --------------------------------------------------------
            # Quantity numeric
            # --------------------------------------------------------

            quantity = pd.to_numeric(
                quantity,
                errors="coerce"
            )

            if pd.isna(quantity):
                continue


            # Skip zero quantity
            if quantity == 0:
                continue


            rows.append({

                "Date":
                    kenya_minguo_to_yyyymmdd(
                        date_value
                    ),

                "Outlet Code":
                    customer_code,

                "Outlet Name":
                    customer_name,

                "Product Code":
                    current_product_code,

                "Product Name":
                    current_product_name,

                "Number of Bottles":
                    quantity
            })


        # ============================================================
        # 6) Build raw transformed dataframe
        # ============================================================

        df_transformed = pd.DataFrame(
            rows
        )


        if df_transformed.empty:

            st.error(
                "❌ 找到 worksheet，但沒有抓到任何有效交易資料。"
            )

            st.stop()


        # ============================================================
        # 7) Clean Raw Fields
        # ============================================================

        df_transformed[
            "Outlet Code"
        ] = normalize_key(
            df_transformed[
                "Outlet Code"
            ]
        )


        df_transformed[
            "Product Code"
        ] = normalize_key(
            df_transformed[
                "Product Code"
            ]
        )


        df_transformed[
            "Number of Bottles"
        ] = (
            pd.to_numeric(
                df_transformed[
                    "Number of Bottles"
                ],
                errors="coerce"
            )
            .fillna(0)
        )


        # Convert integer-looking quantity
        df_transformed[
            "Number of Bottles"
        ] = (
            df_transformed[
                "Number of Bottles"
            ]
            .astype(int)
        )


        # ============================================================
        # 8) Add fixed columns
        # ============================================================

        df_transformed.insert(
            0,
            "Column1",
            "INV"
        )

        df_transformed.insert(
            1,
            "Column2",
            "U"
        )

        df_transformed.insert(
            2,
            "Column3",
            "33010499"
        )

        df_transformed.insert(
            3,
            "Column4",
            "客尼亞客"
        )


        # ============================================================
        # 9) Read Mapping File
        # ============================================================

        try:

            mapping_xls = pd.ExcelFile(
                io.BytesIO(
                    mapping_bytes
                )
            )

            sheets_mapping = (
                mapping_xls.sheet_names
            )

            dfs_mapping = {

                sheet:
                pd.read_excel(
                    io.BytesIO(
                        mapping_bytes
                    ),
                    sheet_name=sheet
                )

                for sheet in
                sheets_mapping
            }

        except Exception as e:

            st.error(
                f"❌ Mapping file 讀取失敗: {e}"
            )

            st.stop()


        # ============================================================
        # 10) SKU Mapping
        # ============================================================

        df_sku_mapping = (
            dfs_mapping[
                "SKU Mapping"
            ].copy()
        )


        required_sku_columns = [

            "ASI_CRM_Offtake_Product__c",
            "ASI_CRM_SKU_Code__c",
            "ASI_CRM_Mapping_Cust_Code__c"

        ]


        missing_sku_columns = [

            c for c in
            required_sku_columns

            if c not in
            df_sku_mapping.columns

        ]


        if missing_sku_columns:

            st.error(
                "❌ SKU Mapping 缺少欄位: "
                + ", ".join(
                    missing_sku_columns
                )
            )

            st.stop()


        # Only mapping belonging to 33010499
        df_sku_mapping = (
            df_sku_mapping[
                normalize_key(
                    df_sku_mapping[
                        "ASI_CRM_Mapping_Cust_Code__c"
                    ]
                )
                == "33010499"
            ]
            .copy()
        )


        # Composite Key
        df_sku_mapping[
            "Prod_CompositeKey"
        ] = (

            normalize_key(
                df_sku_mapping[
                    "ASI_CRM_Offtake_Product__c"
                ]
            )

            + "|"

            + normalize_key(
                df_sku_mapping[
                    "ASI_CRM_Mapping_Cust_Code__c"
                ]
            )

        )


        # Prevent merge row multiplication
        df_sku_mapping = (
            df_sku_mapping
            .drop_duplicates(
                subset=[
                    "Prod_CompositeKey"
                ],
                keep="first"
            )
        )


        df_transformed[
            "Prod_CompositeKey"
        ] = (

            normalize_key(
                df_transformed[
                    "Product Code"
                ]
            )

            + "|33010499"

        )


        df_transformed = (
            df_transformed
            .merge(

                df_sku_mapping[
                    [
                        "Prod_CompositeKey",
                        "ASI_CRM_SKU_Code__c"
                    ]
                ],

                on="Prod_CompositeKey",

                how="left"
            )
        )


        df_transformed.rename(

            columns={

                "ASI_CRM_SKU_Code__c":
                    "SKU Code"

            },

            inplace=True
        )


        df_transformed.drop(

            columns=[
                "Prod_CompositeKey"
            ],

            inplace=True
        )


        # ============================================================
        # 11) Customer Mapping
        # ============================================================

        df_customer_mapping = (
            dfs_mapping[
                "Customer Mapping"
            ]
            .copy()
        )


        required_customer_columns = [

            "ASI_CRM_Offtake_Customer_No__c",
            "ASI_CRM_JDE_Cust_No_Formula__c",
            "ASI_CRM_Mapping_Cust_No__c"

        ]


        missing_customer_columns = [

            c for c in
            required_customer_columns

            if c not in
            df_customer_mapping.columns

        ]


        if missing_customer_columns:

            st.error(
                "❌ Customer Mapping 缺少欄位: "
                + ", ".join(
                    missing_customer_columns
                )
            )

            st.stop()


        # Only 33010499
        df_customer_mapping = (
            df_customer_mapping[
                normalize_key(
                    df_customer_mapping[
                        "ASI_CRM_Mapping_Cust_No__c"
                    ]
                )
                == "33010499"
            ]
            .copy()
        )


        df_customer_mapping[
            "Cust_CompositeKey"
        ] = (

            normalize_key(
                df_customer_mapping[
                    "ASI_CRM_Offtake_Customer_No__c"
                ]
            )

            + "|"

            + normalize_key(
                df_customer_mapping[
                    "ASI_CRM_Mapping_Cust_No__c"
                ]
            )

        )


        # Prevent merge duplication
        df_customer_mapping = (
            df_customer_mapping
            .drop_duplicates(
                subset=[
                    "Cust_CompositeKey"
                ],
                keep="first"
            )
        )


        df_transformed[
            "Cust_CompositeKey"
        ] = (

            normalize_key(
                df_transformed[
                    "Outlet Code"
                ]
            )

            + "|33010499"

        )


        df_transformed = (
            df_transformed
            .merge(

                df_customer_mapping[
                    [
                        "Cust_CompositeKey",
                        "ASI_CRM_JDE_Cust_No_Formula__c"
                    ]
                ],

                on="Cust_CompositeKey",

                how="left"
            )
        )


        df_transformed.rename(

            columns={

                "ASI_CRM_JDE_Cust_No_Formula__c":
                    "PRT Customer Code"

            },

            inplace=True
        )


        df_transformed.drop(

            columns=[
                "Cust_CompositeKey"
            ],

            inplace=True
        )


        # ============================================================
        # 12) Mapping Quality Check
        # ============================================================

        customer_unmapped = (
            df_transformed[
                "PRT Customer Code"
            ]
            .isna()
        )


        sku_unmapped = (
            df_transformed[
                "SKU Code"
            ]
            .isna()
        )


        st.write(
            "### 🔍 Mapping Summary"
        )


        col1, col2, col3 = st.columns(3)


        col1.metric(
            "Total Rows",
            f"{len(df_transformed):,}"
        )


        col2.metric(
            "Customer Unmapped",
            f"{customer_unmapped.sum():,}"
        )


        col3.metric(
            "SKU Unmapped",
            f"{sku_unmapped.sum():,}"
        )


        # ============================================================
        # 13) Reorder columns
        # ============================================================

        column_order = [

            "Column1",
            "Column2",
            "Column3",
            "Column4",

            "PRT Customer Code",
            "Outlet Name",

            "Date",

            "SKU Code",
            "Product Code",
            "Product Name",

            "Number of Bottles"

        ]


        df_transformed = (
            df_transformed[
                column_order
            ]
        )


        # ============================================================
        # 14) Preview
        # ============================================================

        st.write(
            "✅ Processed Data Preview:"
        )


        show_mapping_preview(
            df_transformed
        )


        # ============================================================
        # 15) Export Excel in memory
        # ============================================================

        output = io.BytesIO()


        with pd.ExcelWriter(
            output,
            engine="openpyxl"
        ) as writer:

            df_transformed.to_excel(

                writer,

                index=False,

                header=False

            )


        output.seek(0)


        # ============================================================
        # 16) Download
        # ============================================================

        st.download_button(

            label=(
                "📥 Download Processed File"
            ),

            data=output.getvalue(),

            file_name=(
                "33010499 transformation.xlsx"
            ),

            mime=(
                "application/vnd.openxmlformats-"
                "officedocument.spreadsheetml.sheet"
            )
        )
            

elif transformation_choice == "30030105 上景":

    raw_data_file = st.file_uploader("Upload Raw Sales Data (.xls/.xlsx)", type=["xls", "xlsx"], key="shangjing_raw")
    mapping_file  = st.file_uploader("Upload Mapping File (.xls/.xlsx)",  type=["xls", "xlsx"], key="shangjing_map")

    if raw_data_file is not None and mapping_file is not None:
        from io import BytesIO
        
        def pick_engine(uploaded):
            name = (uploaded.name or "").lower()
            if name.endswith(".xlsx") or ".xlsx" in name:
                return "openpyxl"
            if name.endswith(".xls"):
                return "xlrd"
            return None

        def to_buffer(uploaded_file):
            data = uploaded_file.read()
            return data, BytesIO(data)

        def read_excel_safe(buf_bytes, sheet_name=0, header=None, engine=None, **kwargs):
            try:
                return pd.read_excel(BytesIO(buf_bytes), sheet_name=sheet_name, header=header, engine=engine, **kwargs)
            except Exception:
                try:
                    return pd.read_excel(BytesIO(buf_bytes), sheet_name=sheet_name, header=header, **kwargs)
                except Exception:
                    alt = "openpyxl" if engine == "xlrd" else "xlrd"
                    return pd.read_excel(BytesIO(buf_bytes), sheet_name=sheet_name, header=header, engine=alt, **kwargs)

        def excel_file_safe(buf_bytes, engine=None):
            try:
                return pd.ExcelFile(BytesIO(buf_bytes), engine=engine)
            except Exception:
                try:
                    return pd.ExcelFile(BytesIO(buf_bytes))
                except Exception:
                    alt = "openpyxl" if engine == "xlrd" else "xlrd"
                    return pd.ExcelFile(BytesIO(buf_bytes), engine=alt)

        raw_eng = pick_engine(raw_data_file)
        map_eng = pick_engine(mapping_file)
        raw_bytes, _ = to_buffer(raw_data_file)
        map_bytes, _  = to_buffer(mapping_file)

        xls = excel_file_safe(raw_bytes, engine=raw_eng)
        sheet_name = None
        for sn in xls.sheet_names:
            if str(sn).strip().lower() == "rsmulia":
                sheet_name = sn
                break
        if sheet_name is None:
            sheet_name = xls.sheet_names[0]

        df = read_excel_safe(raw_bytes, sheet_name=sheet_name, header=None, engine=raw_eng)

        try:
            banner = " ".join([str(x) for x in df.iloc[3, :].tolist() if pd.notna(x)])
        except Exception:
            banner = ""
        m = re.search(r"產品條件[:：]\s*([A-Za-z0-9\-]+)", banner)
        prod_code_all = m.group(1).strip().upper() if m else ""

        def minguo_to_ymd(s):
            s = "" if s is None else str(s).strip()
            m = re.match(r"^(\d{3})/(\d{2})/(\d{2})$", s)
            if not m:
                return ""
            y = int(m.group(1)) + 1911
            return f"{y:04d}{int(m.group(2)):02d}{int(m.group(3)):02d}"

        records = []
        current_cust_code = ""
        current_cust_name = ""

        for r in range(len(df)):
            c0 = str(df.iat[r, 0]).strip() if pd.notna(df.iat[r, 0]) else ""
            c1 = str(df.iat[r, 1]).strip() if pd.notna(df.iat[r, 1]) else ""
            c2 = str(df.iat[r, 2]).strip() if (df.shape[1] > 2 and pd.notna(df.iat[r, 2])) else ""
            c3 = str(df.iat[r, 3]).strip() if (df.shape[1] > 3 and pd.notna(df.iat[r, 3])) else ""
            c4 = pd.to_numeric(df.iat[r, 4], errors="coerce") if (df.shape[1] > 4) else None

            if c0.startswith("客戶編號:"):
                mm = re.search(r"客戶編號:\s*([A-Za-z0-9\-]+)\s*\[(.+?)\s*\]", c0)
                if mm:
                    current_cust_code = mm.group(1).strip().upper()
                    current_cust_name = mm.group(2).strip()
                continue

            if c0 in ("銷貨", "銷貨退回"):
                qty = int(c4) if pd.notna(c4) else None
                if qty is not None:
                    if c0 == "銷貨退回":
                        qty = -abs(qty)
                    records.append({
                        "Date": minguo_to_ymd(c1),
                        "CustomerCode_ext": current_cust_code,
                        "CustomerName": current_cust_name or c2,
                        "ProductCode": prod_code_all,
                        "ProductName": c3,
                        "Quantity": qty
                    })

        raw_extracted = pd.DataFrame(records)
        if raw_extracted.empty:
            st.error("No transactional rows parsed from the raw file.")
            st.stop()

        cust_map = read_excel_safe(map_bytes, sheet_name="Customer Mapping", dtype=str, header=0, engine=map_eng)
        sku_map  = read_excel_safe(map_bytes, sheet_name="SKU Mapping",    dtype=str, header=0, engine=map_eng)

        cust_map.columns = cust_map.columns.map(str)
        sku_map.columns  = sku_map.columns.map(str)
        cust_map["ASI_CRM_Mapping_Cust_No__c"]   = cust_map["ASI_CRM_Mapping_Cust_No__c"].astype(str).str.replace(r"\.0$", "", regex=True)
        sku_map["ASI_CRM_Mapping_Cust_Code__c"] = sku_map["ASI_CRM_Mapping_Cust_Code__c"].astype(str).str.replace(r"\.0$", "", regex=True)

        cust_f = cust_map[cust_map["ASI_CRM_Mapping_Cust_No__c"] == "30030105"].copy()
        sku_f  = sku_map[ sku_map["ASI_CRM_Mapping_Cust_Code__c"] == "30030105"].copy()

        def unique_only_map(dfm, key_col, val_col, normalize=lambda s: s):
            tmp = dfm[[key_col, val_col]].dropna().copy()
            tmp["key"] = tmp[key_col].astype(str).map(normalize)
            tmp["val"] = tmp[val_col].astype(str).str.strip()
            counts = tmp.groupby("key")["val"].nunique().reset_index(name="n")
            uniq = set(counts[counts["n"] == 1]["key"])
            tmp = tmp[tmp["key"].isin(uniq)].drop_duplicates(subset="key", keep="first")
            return dict(zip(tmp["key"], tmp["val"]))

        norm_code = lambda s: str(s).strip().upper().replace(" ", "").replace(".0", "")
        norm_sku  = lambda s: str(s).strip().upper()

        m_cust_f = unique_only_map(cust_f,  "ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", norm_code)
        m_cust_g = unique_only_map(cust_map,"ASI_CRM_Offtake_Customer_No__c", "ASI_CRM_JDE_Cust_No_Formula__c", norm_code)
        m_sku_f  = unique_only_map(sku_f,   "ASI_CRM_Offtake_Product__c",     "ASI_CRM_SKU_Code__c",            norm_sku)
        m_sku_g  = unique_only_map(sku_map, "ASI_CRM_Offtake_Product__c",     "ASI_CRM_SKU_Code__c",            norm_sku)

        df_m = raw_extracted.copy()
        df_m["CustomerCode_norm"] = df_m["CustomerCode_ext"].map(norm_code)
        df_m["Customer Code"] = df_m["CustomerCode_norm"].map(m_cust_f).fillna(
                                  df_m["CustomerCode_norm"].map(m_cust_g)
                                ).fillna("")

        df_m["ProductCode_norm"] = df_m["ProductCode"].map(norm_sku)
        df_m["PRT Product Code"] = df_m["ProductCode_norm"].map(m_sku_f).fillna(
                                     df_m["ProductCode_norm"].map(m_sku_g)
                                   ).fillna("")

        final = pd.DataFrame({
            "Type": "INV",
            "Action": "U",
            "GroupCode": "30030105",
            "GroupName": "上景",
            "Customer Code": df_m["Customer Code"],
            "Customer Name": df_m["CustomerName"],
            "Date": df_m["Date"],
            "PRT Product Code": df_m["PRT Product Code"],
            "Product Code": df_m["ProductCode_norm"],
            "Product Name": df_m["ProductName"],
            "Number of Bottles": df_m["Quantity"].astype(int),
        })

        final = protect_unmapped_values(final)
        final = final.groupby(
            ["Type","Action","GroupCode","GroupName",
             "Customer Code","Customer Name","Date",
             "PRT Product Code","Product Code","Product Name"],
            as_index=False,
            dropna=False
        )["Number of Bottles"].sum().sort_values(["Date","Product Code","Customer Name"]).reset_index(drop=True)

        st.write("✅ Processed Data Preview (first 20 rows):")
        show_mapping_preview(final, max_rows=20)

        export_cols = ["Type","Action","GroupCode","GroupName",
                       "Customer Code","Customer Name","Date",
                       "PRT Product Code","Product Code","Product Name","Number of Bottles"]
        out_name = "30030105_上景_transformation.xlsx"
        final[export_cols].to_excel(out_name, index=False, header=False)
        with open(out_name, "rb") as f:
            st.download_button("📥 Download Processed File", f, file_name=out_name)
