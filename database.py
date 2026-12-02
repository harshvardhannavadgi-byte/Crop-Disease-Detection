import sqlite3


# ============================================================
# DATABASE FILE
# ============================================================

DATABASE_NAME = "predictions.db"


# ============================================================
# CREATE / UPDATE DATABASE
# ============================================================

def create_database():

    connection = sqlite3.connect(DATABASE_NAME)
    cursor = connection.cursor()

    # Create table if it does not exist
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            crop TEXT NOT NULL,
            condition TEXT NOT NULL,
            confidence REAL NOT NULL,
            status TEXT NOT NULL,
            image_name TEXT,
            prediction_date TEXT NOT NULL,
            prediction_time TEXT NOT NULL,
            location TEXT,
            latitude REAL,
            longitude REAL
        )
    """)

    # Get existing columns
    cursor.execute("PRAGMA table_info(predictions)")

    columns = [
        row[1]
        for row in cursor.fetchall()
    ]

    # ========================================================
    # IMAGE COLUMN MIGRATION
    # ========================================================

    # Older database may have "image" instead of "image_name"
    if "image_name" not in columns:

        if "image" in columns:

            cursor.execute("""
                ALTER TABLE predictions
                RENAME COLUMN image TO image_name
            """)

            print("Renamed old column 'image' to 'image_name'")

        else:

            cursor.execute("""
                ALTER TABLE predictions
                ADD COLUMN image_name TEXT
            """)

            print("Added missing column 'image_name'")

    # ========================================================
    # GIS COLUMN MIGRATION
    # ========================================================

    if "location" not in columns:

        cursor.execute("""
            ALTER TABLE predictions
            ADD COLUMN location TEXT
        """)

        print("Added missing column 'location'")

    if "latitude" not in columns:

        cursor.execute("""
            ALTER TABLE predictions
            ADD COLUMN latitude REAL
        """)

        print("Added missing column 'latitude'")

    if "longitude" not in columns:

        cursor.execute("""
            ALTER TABLE predictions
            ADD COLUMN longitude REAL
        """)

        print("Added missing column 'longitude'")

    connection.commit()
    connection.close()


# ============================================================
# SAVE PREDICTION
# ============================================================

def save_prediction(
    crop,
    condition,
    confidence,
    status,
    image_name,
    prediction_date,
    prediction_time,
    location,
    latitude,
    longitude
):

    connection = sqlite3.connect(DATABASE_NAME)
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO predictions (
            crop,
            condition,
            confidence,
            status,
            image_name,
            prediction_date,
            prediction_time,
            location,
            latitude,
            longitude
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        crop,
        condition,
        confidence,
        status,
        image_name,
        prediction_date,
        prediction_time,
        location,
        latitude,
        longitude
    ))

    connection.commit()
    connection.close()


# ============================================================
# GET ALL PREDICTIONS
# ============================================================

def get_predictions():

    connection = sqlite3.connect(DATABASE_NAME)
    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            id,
            crop,
            condition,
            confidence,
            status,
            image_name,
            prediction_date,
            prediction_time,
            location,
            latitude,
            longitude
        FROM predictions
        ORDER BY id DESC
    """)

    records = cursor.fetchall()

    connection.close()

    return records


# ============================================================
# TEST / CREATE DATABASE
# ============================================================

if __name__ == "__main__":

    create_database()

    print()
    print("Database created/updated successfully!")
    print("Database file:", DATABASE_NAME)

    # Show final database structure
    connection = sqlite3.connect(DATABASE_NAME)
    cursor = connection.cursor()

    cursor.execute("PRAGMA table_info(predictions)")

    print()
    print("Database columns:")

    for column in cursor.fetchall():
        print(column[1])

    connection.close()