# scripts/preprocess_data.py
import os
import pandas as pd

# Northeast India states
NE_STATES = [
    "Assam",
    "Arunachal Pradesh",
    "Manipur",
    "Meghalaya",
    "Mizoram",
    "Nagaland",
    "Tripura",
    "Sikkim",
]

RAW_PATH = os.path.join("data", "raw", "india_crop_data.csv")
OUT_PATH = os.path.join("data", "processed", "ne_crop_data.csv")


def find_column(df, candidates, logical_name):
    """
    Try to find a column in df whose name is in candidates.
    Raise a helpful error if not found.
    """
    for c in candidates:
        if c in df.columns:
            return c
    # If we reach here, nothing matched
    print("\n[ERROR] Could not find a column for:", logical_name)
    print("Tried names:", candidates)
    print("Available columns in your CSV are:")
    print(list(df.columns))
    raise KeyError(f"No suitable column found for {logical_name}")


def main():
    print("Loading raw dataset from:", RAW_PATH)
    df = pd.read_csv(RAW_PATH)
    df.columns = df.columns.str.strip()

    df.rename(
    columns={
        "State": "State_Name",
        "District": "District_Name",
        "Area": "Area"
    },
    inplace=True
)

    




    #strip spaces from column names like 'District ' -> 'District'
    df.columns = [c.strip() for c in df.columns]

    print("Columns in the raw file (after stripping spaces):")
    print(list(df.columns))

    # ---- Detect actual column names in your file ----
    state_col = find_column(df, ["State_Name", "State", "STATE", "state"], "State")
    district_col = find_column(df, ["District_Name", "District", "DISTRICT", "district"], "District")
    year_col = find_column(df, ["Crop_Year", "Year", "YEAR", "year"], "Year")
    season_col = find_column(df, ["Season", "SEASON", "season"], "Season")
    crop_col = find_column(df, ["Crop", "CROP", "crop"], "Crop")
    area_col = find_column(df, ["Area", "AREA", "area", "Area_Ha", "Area_ha"], "Area")
    production_col = find_column(df, ["Production", "PRODUCTION", "production", "Yield", "YIELD"], "Production")

    print("\nUsing column mapping:")
    print(" State    ->", state_col)
    print(" District ->", district_col)
    print(" Year     ->", year_col)
    print(" Season   ->", season_col)
    print(" Crop     ->", crop_col)
    print(" Area     ->", area_col)
    print(" Prod.    ->", production_col)

    # ---- Filter to NE states ----
    print("\nFiltering Northeast India states...")
    df = df[df[state_col].isin(NE_STATES)]

    # ---- Remove invalid rows ----
    print("Removing rows with non-positive Area/Production...")
    df = df[df[area_col] > 0]
    df = df[df[production_col] > 0]

    print("Dropping rows with missing important values...")
    df = df.dropna(
        subset=[
            state_col,
            district_col,
            year_col,
            season_col,
            crop_col,
            area_col,
            production_col,
        ]
    )

    # ---- Compute yield ----
    print("Computing yield = Production / Area ...")
    df["ProductionPerArea"] = df[production_col] / df[area_col]

    # ---- Rename columns to standard ones ----
    print("Renaming columns to standard names...")
    df = df.rename(
        columns={
            state_col: "State_Name",
            district_col: "District_Name",
            year_col: "Crop_Year",
            season_col: "Season",
            crop_col: "Crop",
            area_col: "Area",
            production_col: "Production",
        }
    )


    # load district climate dataset
    climate = pd.read_csv("data/raw/ne_district_climate.csv")

    # standardize district names
    df["District_Name"] = df["District_Name"].str.strip().str.upper()
    climate["District_Name"] = climate["District_Name"].str.strip().str.upper()

    #merge crop and climate dataset
    df = df.merge(
        climate,
        on=["State_Name","District_Name"],
        how="left"
    )

    df["Avg_Temperature"] = df["Avg_Temperature"].fillna(df["Avg_Temperature"].mean())
    df["Total_Rainfall"] = df["Total_Rainfall"].fillna(df["Total_Rainfall"].mean())

    # ---- Save processed file ----
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    print("\nSaving processed NE dataset to:", OUT_PATH)
    df.to_csv(OUT_PATH, index=False)
    print("Done! Rows in NE file:", len(df))


if __name__ == "__main__":
    main()
