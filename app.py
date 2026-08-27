import streamlit as st
import pandas as pd
import sqlite3
import joblib
import os
import hashlib
import secrets
from datetime import datetime


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="HostelHelp AI",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PROFESSIONAL NAVY BLUE / WHITE THEME
# ============================================================

st.markdown(
    """
    <style>

    /* Main application background */
    .stApp {
        background-color: #f8fafc;
    }

    /* Main content */
    .main {
        background-color: #f8fafc;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #0f2747;
    }

    section[data-testid="stSidebar"] * {
        color: white !important;
    }

    /* Buttons */
    .stButton > button {
        background-color: #163d6b;
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.55rem 1rem;
    }

    .stButton > button:hover {
        background-color: #0f2747;
        color: white;
        border: none;
    }

    /* Primary buttons */
    button[kind="primary"] {
        background-color: #163d6b !important;
        color: white !important;
        border-radius: 8px !important;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #dbe4ef;
        border-radius: 10px;
        padding: 15px;
    }

    /* Inputs */
    .stTextInput input,
    .stTextArea textarea,
    .stSelectbox div[data-baseweb="select"] {
        border-radius: 8px;
    }

    /* Headers */
    h1, h2, h3 {
        color: #0f2747;
    }

    /* Divider */
    hr {
        border-color: #dbe4ef;
    }

    /* Info boxes */
    div[data-testid="stAlert"] {
        border-radius: 8px;
    }

    /* Dataframe */
    div[data-testid="stDataFrame"] {
        border-radius: 8px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# PATHS
# ============================================================

APP_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_DIR = os.path.dirname(APP_DIR)

DATA_PATH = os.path.join(
    APP_DIR,
    "d1_nlp.csv"
)

MODEL_DIR = os.path.join(
    PROJECT_DIR,
    "models"
)

DB_PATH = os.path.join(
    APP_DIR,
    "hostelhelp.db"
)


# ============================================================
# MODEL FILES
# ============================================================

CATEGORY_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "hostel_category_svm.pkl"
)

CATEGORY_TFIDF_PATH = os.path.join(
    MODEL_DIR,
    "hostel_category_tfidf.pkl"
)

PRIORITY_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "hostel_priority_svm.pkl"
)

PRIORITY_TFIDF_PATH = os.path.join(
    MODEL_DIR,
    "hostel_priority_tfidf.pkl"
)


# ============================================================
# SESSION STATE
# ============================================================

def initialize_session():

    defaults = {
        "authenticated": False,
        "user_type": None,
        "student_id": None,
        "student_name": None,
        "student_email": None,
        "student_department": None,
        "confirm_delete_one": False,
        "delete_target": None
    }

    for key, value in defaults.items():

        if key not in st.session_state:
            st.session_state[key] = value


initialize_session()


# ============================================================
# DATASET
# ============================================================

@st.cache_data
def load_dataset():

    if not os.path.exists(DATA_PATH):
        return pd.DataFrame()

    try:

        df = pd.read_csv(DATA_PATH)

        df.columns = [
            str(col).strip()
            for col in df.columns
        ]

        return df

    except Exception as e:

        st.error("Unable to read d1_nlp.csv.")
        st.exception(e)

        return pd.DataFrame()


dataset = load_dataset()


if dataset.empty:

    st.error("❌ d1_nlp.csv was not found.")

    st.write("Expected location:")

    st.code(DATA_PATH)

    st.stop()


# ============================================================
# DATASET VALUES
# ============================================================

def get_values(column):

    if column not in dataset.columns:
        return []

    values = (
        dataset[column]
        .dropna()
        .astype(str)
        .str.strip()
    )

    values = values[
        (values != "") &
        (values.str.lower() != "nan") &
        (values.str.lower() != "none")
    ]

    return sorted(
        values.unique().tolist()
    )


HOSTELS = get_values("hostel")
DEPARTMENTS = get_values("department")
FLOORS = get_values("floor")
WINGS = get_values("wing")
LOCATIONS = get_values("location")


# ============================================================
# DATABASE CONNECTION
# ============================================================

def get_connection():

    conn = sqlite3.connect(
        DB_PATH,
        check_same_thread=False
    )

    conn.execute(
        "PRAGMA foreign_keys = ON"
    )

    return conn


# ============================================================
# DATABASE INITIALIZATION
# ============================================================

def initialize_database():

    conn = get_connection()

    cursor = conn.cursor()

    # --------------------------------------------------------
    # STUDENTS
    # --------------------------------------------------------

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS students
        (
            student_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            department TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )

    # --------------------------------------------------------
    # COMPLAINTS
    # --------------------------------------------------------

    cursor.execute(
        """
        SELECT name
        FROM sqlite_master
        WHERE type='table'
        AND name='complaints'
        """
    )

    complaints_exists = cursor.fetchone()

    if not complaints_exists:

        cursor.execute(
            """
            CREATE TABLE complaints
            (
                db_id INTEGER PRIMARY KEY AUTOINCREMENT,

                complaint_id TEXT UNIQUE NOT NULL,

                student_id INTEGER,

                student_name TEXT,

                student_email TEXT,

                complaint_text TEXT NOT NULL,

                hostel TEXT NOT NULL,

                department TEXT NOT NULL,

                floor TEXT NOT NULL,

                wing TEXT NOT NULL,

                location TEXT NOT NULL,

                category TEXT NOT NULL,

                issue TEXT,

                priority TEXT NOT NULL,

                assigned_department TEXT,

                status TEXT NOT NULL,

                created_date TEXT NOT NULL,

                resolved_date TEXT,

                resolution_days REAL,

                FOREIGN KEY(student_id)
                REFERENCES students(student_id)
            )
            """
        )

    else:

        cursor.execute(
            "PRAGMA table_info(complaints)"
        )

        existing_columns = [
            row[1]
            for row in cursor.fetchall()
        ]

        # If db_id doesn't exist, create a fresh compatible table
        if "db_id" not in existing_columns:

            try:

                cursor.execute(
                    """
                    ALTER TABLE complaints
                    RENAME TO complaints_old
                    """
                )

                cursor.execute(
                    """
                    CREATE TABLE complaints
                    (
                        db_id INTEGER PRIMARY KEY AUTOINCREMENT,

                        complaint_id TEXT UNIQUE NOT NULL,

                        student_id INTEGER,

                        student_name TEXT,

                        student_email TEXT,

                        complaint_text TEXT NOT NULL,

                        hostel TEXT NOT NULL,

                        department TEXT NOT NULL,

                        floor TEXT NOT NULL,

                        wing TEXT NOT NULL,

                        location TEXT NOT NULL,

                        category TEXT NOT NULL,

                        issue TEXT,

                        priority TEXT NOT NULL,

                        assigned_department TEXT,

                        status TEXT NOT NULL,

                        created_date TEXT NOT NULL,

                        resolved_date TEXT,

                        resolution_days REAL,

                        FOREIGN KEY(student_id)
                        REFERENCES students(student_id)
                    )
                    """
                )

            except Exception:
                pass

    conn.commit()
    conn.close()


initialize_database()


# ============================================================
# PASSWORD HASHING
# ============================================================

def hash_password(password):

    salt = secrets.token_hex(16)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        120000
    )

    return (
        salt +
        "$" +
        password_hash.hex()
    )


def verify_password(password, stored_hash):

    try:

        salt, saved_hash = stored_hash.split("$")

        password_hash = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            120000
        )

        return secrets.compare_digest(
            password_hash.hex(),
            saved_hash
        )

    except Exception:

        return False


# ============================================================
# STUDENT REGISTRATION
# ============================================================

def register_student(
    name,
    email,
    department,
    password
):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT student_id
        FROM students
        WHERE LOWER(email) = LOWER(?)
        """,
        (email,)
    )

    existing = cursor.fetchone()

    if existing:

        conn.close()

        return False, "An account with this email already exists."

    password_hash = hash_password(password)

    created_at = datetime.now().strftime(
        "%d-%m-%Y %I:%M:%S %p"
    )

    try:

        cursor.execute(
            """
            INSERT INTO students
            (
                name,
                email,
                department,
                password_hash,
                created_at
            )
            VALUES
            (?, ?, ?, ?, ?)
            """,
            (
                name,
                email,
                department,
                password_hash,
                created_at
            )
        )

        conn.commit()
        conn.close()

        return True, "Account created successfully."

    except Exception as e:

        conn.close()

        return False, str(e)


# ============================================================
# STUDENT AUTHENTICATION
# ============================================================

def authenticate_student(
    email,
    password
):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT
            student_id,
            name,
            email,
            department,
            password_hash
        FROM students
        WHERE LOWER(email) = LOWER(?)
        """,
        (email,)
    )

    student = cursor.fetchone()

    conn.close()

    if student is None:
        return None

    if not verify_password(
        password,
        student[4]
    ):
        return None

    return {
        "student_id": student[0],
        "name": student[1],
        "email": student[2],
        "department": student[3]
    }


# ============================================================
# ADMIN LOGIN
# ============================================================

ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "admin123"


def authenticate_admin(
    username,
    password
):

    return (
        username == ADMIN_USERNAME
        and
        password == ADMIN_PASSWORD
    )


# ============================================================
# LOAD ML MODELS
# ============================================================

@st.cache_resource
def load_models():

    category_model = joblib.load(
        CATEGORY_MODEL_PATH
    )

    category_tfidf = joblib.load(
        CATEGORY_TFIDF_PATH
    )

    priority_model = joblib.load(
        PRIORITY_MODEL_PATH
    )

    priority_tfidf = joblib.load(
        PRIORITY_TFIDF_PATH
    )

    return (
        category_model,
        category_tfidf,
        priority_model,
        priority_tfidf
    )


try:

    (
        category_model,
        category_tfidf,
        priority_model,
        priority_tfidf
    ) = load_models()

except Exception as e:

    st.error(
        "❌ Unable to load ML models."
    )

    st.write("Expected model folder:")

    st.code(MODEL_DIR)

    st.exception(e)

    st.stop()


# ============================================================
# ML PREDICTIONS
# ============================================================

def predict_category(text):

    vector = category_tfidf.transform(
        [text]
    )

    return category_model.predict(
        vector
    )[0]


def predict_priority(text):

    vector = priority_tfidf.transform(
        [text]
    )

    return priority_model.predict(
        vector
    )[0]


# ============================================================
# ASSIGNED DEPARTMENT
# ============================================================

def get_assigned_department(category):

    mapping = {

        "Plumbing":
            "Plumbing Maintenance",

        "Electrical":
            "Electrical Maintenance",

        "Furniture":
            "Hostel Maintenance",

        "Cleanliness":
            "Housekeeping",

        "Network":
            "IT Support",

        "Security":
            "Security"
    }

    return mapping.get(
        category,
        "Hostel Administration"
    )


# ============================================================
# GENERATE COMPLAINT ID
# ============================================================

def generate_complaint_id():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT db_id
        FROM complaints
        WHERE db_id IS NOT NULL
        ORDER BY db_id DESC
        LIMIT 1
        """
    )

    result = cursor.fetchone()

    conn.close()

    if result is None:
        number = 1
    else:
        number = int(result[0]) + 1

    return f"HH-{number:05d}"


# ============================================================
# SAVE COMPLAINT
# ============================================================

def save_complaint(
    student_id,
    student_name,
    student_email,
    complaint_text,
    hostel,
    department,
    floor,
    wing,
    location,
    category,
    priority
):

    complaint_id = generate_complaint_id()

    now = datetime.now()

    created_datetime = now.strftime(
        "%d-%m-%Y %I:%M:%S %p"
    )

    assigned_department = (
        get_assigned_department(category)
    )

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO complaints
        (
            complaint_id,
            student_id,
            student_name,
            student_email,
            complaint_text,
            hostel,
            department,
            floor,
            wing,
            location,
            category,
            issue,
            priority,
            assigned_department,
            status,
            created_date,
            resolved_date,
            resolution_days
        )
        VALUES
        (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?, ?, ?
        )
        """,
        (
            complaint_id,
            student_id,
            student_name,
            student_email,
            complaint_text,
            hostel,
            department,
            floor,
            wing,
            location,
            category,
            category,
            priority,
            assigned_department,
            "Pending",
            created_datetime,
            None,
            None
        )
    )

    conn.commit()
    conn.close()

    return (
        complaint_id,
        created_datetime,
        assigned_department
    )


# ============================================================
# GET ALL COMPLAINTS
# ============================================================

def get_complaints():

    conn = get_connection()

    df = pd.read_sql_query(
        """
        SELECT *
        FROM complaints
        ORDER BY db_id DESC
        """,
        conn
    )

    conn.close()

    return df


# ============================================================
# GET STUDENT COMPLAINTS
# ============================================================

def get_student_complaints(student_id):

    conn = get_connection()

    df = pd.read_sql_query(
        """
        SELECT *
        FROM complaints
        WHERE student_id = ?
        ORDER BY db_id DESC
        """,
        conn,
        params=(student_id,)
    )

    conn.close()

    return df


# ============================================================
# UPDATE COMPLAINT STATUS
# ============================================================

def update_status(
    complaint_id,
    new_status,
    student_id=None
):

    conn = get_connection()
    cursor = conn.cursor()

    if student_id is None:

        cursor.execute(
            """
            SELECT created_date
            FROM complaints
            WHERE complaint_id = ?
            """,
            (complaint_id,)
        )

    else:

        cursor.execute(
            """
            SELECT created_date
            FROM complaints
            WHERE complaint_id = ?
            AND student_id = ?
            """,
            (
                complaint_id,
                student_id
            )
        )

    result = cursor.fetchone()

    if result is None:

        conn.close()

        return False

    created_value = result[0]

    try:

        created_datetime = datetime.strptime(
            created_value,
            "%d-%m-%Y %I:%M:%S %p"
        )

    except Exception:

        try:

            created_datetime = datetime.strptime(
                created_value,
                "%d-%m-%Y"
            )

        except Exception:

            created_datetime = datetime.now()

    if new_status == "Resolved":

        resolved_datetime = datetime.now()

        resolved_value = (
            resolved_datetime.strftime(
                "%d-%m-%Y %I:%M:%S %p"
            )
        )

        resolution_days = (
            resolved_datetime -
            created_datetime
        ).total_seconds() / 86400

        if student_id is None:

            cursor.execute(
                """
                UPDATE complaints
                SET
                    status = ?,
                    resolved_date = ?,
                    resolution_days = ?
                WHERE complaint_id = ?
                """,
                (
                    new_status,
                    resolved_value,
                    round(
                        resolution_days,
                        2
                    ),
                    complaint_id
                )
            )

        else:

            cursor.execute(
                """
                UPDATE complaints
                SET
                    status = ?,
                    resolved_date = ?,
                    resolution_days = ?
                WHERE complaint_id = ?
                AND student_id = ?
                """,
                (
                    new_status,
                    resolved_value,
                    round(
                        resolution_days,
                        2
                    ),
                    complaint_id,
                    student_id
                )
            )

    else:

        if student_id is None:

            cursor.execute(
                """
                UPDATE complaints
                SET
                    status = ?,
                    resolved_date = NULL,
                    resolution_days = NULL
                WHERE complaint_id = ?
                """,
                (
                    new_status,
                    complaint_id
                )
            )

        else:

            cursor.execute(
                """
                UPDATE complaints
                SET
                    status = ?,
                    resolved_date = NULL,
                    resolution_days = NULL
                WHERE complaint_id = ?
                AND student_id = ?
                """,
                (
                    new_status,
                    complaint_id,
                    student_id
                )
            )

    conn.commit()

    updated = cursor.rowcount

    conn.close()

    return updated > 0


# ============================================================
# DELETE STUDENT COMPLAINT
# ============================================================

def delete_student_complaint(
    complaint_id,
    student_id
):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        DELETE FROM complaints
        WHERE complaint_id = ?
        AND student_id = ?
        """,
        (
            complaint_id,
            student_id
        )
    )

    deleted = cursor.rowcount

    conn.commit()
    conn.close()

    return deleted


# ============================================================
# FORMAT DISPLAY DATA
# ============================================================

def prepare_display_data(df):

    if df.empty:
        return df.copy()

    result = df.copy()

    if "created_date" in result.columns:

        created = pd.to_datetime(
            result["created_date"],
            format="%d-%m-%Y %I:%M:%S %p",
            errors="coerce"
        )

        result["Created Date"] = (
            created.dt.strftime(
                "%d-%m-%Y"
            )
        )

        result["Created Time"] = (
            created.dt.strftime(
                "%I:%M:%S %p"
            )
        )

    if "resolved_date" in result.columns:

        resolved = pd.to_datetime(
            result["resolved_date"],
            format="%d-%m-%Y %I:%M:%S %p",
            errors="coerce"
        )

        result["Resolved Date"] = (
            resolved.dt.strftime(
                "%d-%m-%Y"
            )
        )

        result["Resolved Time"] = (
            resolved.dt.strftime(
                "%I:%M:%S %p"
            )
        )

    for column in [
        "Created Date",
        "Created Time",
        "Resolved Date",
        "Resolved Time"
    ]:

        if column in result.columns:

            result[column] = (
                result[column]
                .fillna("-")
            )

    return result


# ============================================================
# LOGOUT
# ============================================================

def logout():

    for key in [
        "authenticated",
        "user_type",
        "student_id",
        "student_name",
        "student_email",
        "student_department"
    ]:

        st.session_state[key] = (
            False
            if key == "authenticated"
            else None
        )

    st.rerun()


# ============================================================
# LOGIN PAGE
# ============================================================

if not st.session_state["authenticated"]:

    # --------------------------------------------------------
    # PROFESSIONAL LOGIN HEADER
    # --------------------------------------------------------

    st.markdown(
        "<br>",
        unsafe_allow_html=True
    )

    left, center, right = st.columns(
        [1, 2, 1]
    )

    with center:

        st.title(
            "🏠 HostelHelp AI"
        )

        st.caption(
            "Smart Hostel Complaint Management System"
        )

        st.divider()

        st.subheader(
            "Welcome Back"
        )

        st.write(
            "Sign in to access your HostelHelp AI portal."
        )

        st.write("")

        login_type = st.radio(
            "Select Portal",
            [
                "👨‍🎓 Student Portal",
                "👨‍💼 Administrator Portal"
            ],
            horizontal=True
        )

        st.divider()

        # ====================================================
        # STUDENT PORTAL
        # ====================================================

        if login_type == "👨‍🎓 Student Portal":

            student_mode = st.radio(
                "Account",
                [
                    "🔐 Login",
                    "📝 Create Account"
                ],
                horizontal=True
            )

            if student_mode == "🔐 Login":

                st.subheader(
                    "Student Login"
                )

                st.caption(
                    "Use your registered student account to continue."
                )

                email = st.text_input(
                    "Email Address",
                    placeholder="Enter your email address"
                )

                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password"
                )

                login_button = st.button(
                    "🔐 Login",
                    type="primary",
                    use_container_width=True
                )

                if login_button:

                    email = email.strip()

                    if not email or not password:

                        st.warning(
                            "⚠️ Please enter email and password."
                        )

                    else:

                        student = authenticate_student(
                            email,
                            password
                        )

                        if student:

                            st.session_state[
                                "authenticated"
                            ] = True

                            st.session_state[
                                "user_type"
                            ] = "student"

                            st.session_state[
                                "student_id"
                            ] = student["student_id"]

                            st.session_state[
                                "student_name"
                            ] = student["name"]

                            st.session_state[
                                "student_email"
                            ] = student["email"]

                            st.session_state[
                                "student_department"
                            ] = student["department"]

                            st.rerun()

                        else:

                            st.error(
                                "❌ Incorrect email or password."
                            )

            else:

                st.subheader(
                    "Create Student Account"
                )

                name = st.text_input(
                    "Full Name",
                    placeholder="Enter your full name"
                )

                email = st.text_input(
                    "Email Address",
                    placeholder="Enter your email address"
                )

                if DEPARTMENTS:

                    department = st.selectbox(
                        "Department",
                        DEPARTMENTS
                    )

                else:

                    department = st.text_input(
                        "Department"
                    )

                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Create a password"
                )

                confirm_password = st.text_input(
                    "Confirm Password",
                    type="password",
                    placeholder="Re-enter your password"
                )

                register_button = st.button(
                    "📝 Create Account",
                    type="primary",
                    use_container_width=True
                )

                if register_button:

                    name = name.strip()
                    email = email.strip()

                    if not name:

                        st.warning(
                            "⚠️ Please enter your name."
                        )

                    elif not email:

                        st.warning(
                            "⚠️ Please enter your email."
                        )

                    elif "@" not in email:

                        st.warning(
                            "⚠️ Please enter a valid email."
                        )

                    elif not password:

                        st.warning(
                            "⚠️ Please create a password."
                        )

                    elif len(password) < 6:

                        st.warning(
                            "⚠️ Password should contain "
                            "at least 6 characters."
                        )

                    elif password != confirm_password:

                        st.error(
                            "❌ Passwords do not match."
                        )

                    else:

                        success, message = register_student(
                            name,
                            email,
                            department,
                            password
                        )

                        if success:

                            st.success(
                                "✅ Account created successfully!"
                            )

                            st.info(
                                "You can now login using "
                                "your email and password."
                            )

                        else:

                            st.error(
                                f"❌ {message}"
                            )

        # ====================================================
        # ADMIN PORTAL
        # ====================================================

        else:

            st.subheader(
                "Administrator Login"
            )

            st.caption(
                "Authorized administrators only."
            )

            username = st.text_input(
                "Username",
                placeholder="Enter admin username"
            )

            password = st.text_input(
                "Password",
                type="password",
                placeholder="Enter admin password"
            )

            login_button = st.button(
                "🔐 Admin Login",
                type="primary",
                use_container_width=True
            )

            if login_button:

                if authenticate_admin(
                    username.strip(),
                    password
                ):

                    st.session_state[
                        "authenticated"
                    ] = True

                    st.session_state[
                        "user_type"
                    ] = "admin"

                    st.rerun()

                else:

                    st.error(
                        "❌ Incorrect admin username or password."
                    )

        st.divider()

        st.caption(
            "HostelHelp AI • TF-IDF + LinearSVC • SQLite"
        )

    st.stop()


# ============================================================
# STUDENT APPLICATION
# ============================================================

if st.session_state["user_type"] == "student":

    student_name = st.session_state[
        "student_name"
    ]

    student_email = st.session_state[
        "student_email"
    ]

    student_department = st.session_state[
        "student_department"
    ]

    student_id = st.session_state[
        "student_id"
    ]

    # ========================================================
    # STUDENT SIDEBAR
    # ========================================================

    st.sidebar.title(
        "🏠 HostelHelp AI"
    )

    st.sidebar.caption(
        "Student Portal"
    )

    st.sidebar.divider()

    st.sidebar.success(
        "🟢 Logged in"
    )

    st.sidebar.write(
        f"👤 **{student_name}**"
    )

    st.sidebar.write(
        f"🎓 {student_department}"
    )

    st.sidebar.write(
        f"📧 {student_email}"
    )

    st.sidebar.divider()

    student_page = st.sidebar.radio(
        "MENU",
        [
            "🏠 Student Home",
            "📝 New Complaint",
            "📋 My Complaints"
        ]
    )

    st.sidebar.divider()

    if st.sidebar.button(
        "🚪 Logout",
        use_container_width=True
    ):

        logout()

    # ========================================================
    # STUDENT HOME
    # ========================================================

    if student_page == "🏠 Student Home":

        st.title(
            f"Welcome, {student_name}"
        )

        st.caption(
            "Student Complaint Portal"
        )

        st.divider()

        complaints = get_student_complaints(
            student_id
        )

        total = len(complaints)

        pending = len(
            complaints[
                complaints["status"] == "Pending"
            ]
        )

        in_progress = len(
            complaints[
                complaints["status"] == "In Progress"
            ]
        )

        resolved = len(
            complaints[
                complaints["status"] == "Resolved"
            ]
        )

        c1, c2, c3, c4 = st.columns(4)

        with c1:

            st.metric(
                "My Complaints",
                total
            )

        with c2:

            st.metric(
                "🟡 Pending",
                pending
            )

        with c3:

            st.metric(
                "🔵 In Progress",
                in_progress
            )

        with c4:

            st.metric(
                "🟢 Resolved",
                resolved
            )

        st.divider()

        st.subheader(
            "My Profile"
        )

        p1, p2, p3 = st.columns(3)

        with p1:

            st.info(
                f"**Name**\n\n{student_name}"
            )

        with p2:

            st.info(
                f"**Email**\n\n{student_email}"
            )

        with p3:

            st.info(
                f"**Department**\n\n{student_department}"
            )

        st.divider()

        st.subheader(
            "Recent Complaints"
        )

        if complaints.empty:

            st.info(
                "📭 You haven't submitted any complaints yet."
            )

        else:

            recent = prepare_display_data(
                complaints.head(5)
            )

            recent = recent[
                [
                    "complaint_id",
                    "complaint_text",
                    "hostel",
                    "location",
                    "category",
                    "priority",
                    "status",
                    "Created Date",
                    "Created Time"
                ]
            ]

            recent.columns = [
                "Complaint ID",
                "Complaint",
                "Hostel",
                "Location",
                "Category",
                "Priority",
                "Status",
                "Created Date",
                "Created Time"
            ]

            st.dataframe(
                recent,
                use_container_width=True,
                hide_index=True
            )

    # ========================================================
    # NEW COMPLAINT
    # ========================================================

    elif student_page == "📝 New Complaint":

        st.title(
            "📝 Submit New Complaint"
        )

        st.caption(
            "Your account information will automatically "
            "be attached to this complaint."
        )

        st.divider()

        st.subheader(
            "Student Information"
        )

        s1, s2, s3 = st.columns(3)

        with s1:

            st.info(
                f"**Name**\n\n{student_name}"
            )

        with s2:

            st.info(
                f"**Email**\n\n{student_email}"
            )

        with s3:

            st.info(
                f"**Department**\n\n{student_department}"
            )

        st.divider()

        st.subheader(
            "Complaint Location"
        )

        l1, l2, l3 = st.columns(3)

        with l1:

            hostel = st.selectbox(
                "🏠 Hostel",
                HOSTELS
            )

            floor = st.selectbox(
                "🏢 Floor",
                FLOORS
            )

        with l2:

            wing = st.selectbox(
                "🪽 Wing",
                WINGS
            )

            location = st.selectbox(
                "🚪 Location / Room",
                LOCATIONS
            )

        with l3:

            st.info(
                "Department is taken from "
                "your student account."
            )

            st.write(
                f"🎓 **{student_department}**"
            )

        st.divider()

        st.subheader(
            "Complaint Description"
        )

        complaint_text = st.text_area(
            "Describe your problem",
            placeholder=(
                "Example: Water is leaking from "
                "the bathroom tap in my room."
            ),
            height=180
        )

        st.caption(
            "💡 Describe the problem clearly so that "
            "the AI model can classify it."
        )

        submit = st.button(
            "🤖 Analyze & Submit Complaint",
            type="primary",
            use_container_width=True
        )

        if submit:

            if not complaint_text.strip():

                st.warning(
                    "⚠️ Please enter a complaint description."
                )

            else:

                try:

                    with st.spinner(
                        "🤖 HostelHelp AI is analyzing your complaint..."
                    ):

                        category = predict_category(
                            complaint_text
                        )

                        priority = predict_priority(
                            complaint_text
                        )

                        (
                            complaint_id,
                            created_datetime,
                            assigned_department
                        ) = save_complaint(
                            student_id,
                            student_name,
                            student_email,
                            complaint_text.strip(),
                            hostel,
                            student_department,
                            floor,
                            wing,
                            location,
                            category,
                            priority
                        )

                    st.success(
                        "✅ Complaint submitted successfully!"
                    )

                    st.divider()

                    st.subheader(
                        "AI Analysis"
                    )

                    r1, r2, r3, r4 = st.columns(4)

                    with r1:

                        st.metric(
                            "Complaint ID",
                            complaint_id
                        )

                    with r2:

                        st.metric(
                            "Category",
                            category
                        )

                    with r3:

                        st.metric(
                            "Priority",
                            priority
                        )

                    with r4:

                        st.metric(
                            "Status",
                            "Pending"
                        )

                    st.divider()

                    st.subheader(
                        "Complaint Details"
                    )

                    d1, d2 = st.columns(2)

                    with d1:

                        st.write(
                            f"**🏠 Hostel:** {hostel}"
                        )

                        st.write(
                            f"**🎓 Department:** "
                            f"{student_department}"
                        )

                        st.write(
                            f"**🏢 Floor:** {floor}"
                        )

                        st.write(
                            f"**🪽 Wing:** {wing}"
                        )

                        st.write(
                            f"**🚪 Location:** {location}"
                        )

                    with d2:

                        st.write(
                            f"**🧰 Category:** {category}"
                        )

                        st.write(
                            f"**🚨 Priority:** {priority}"
                        )

                        st.write(
                            f"**👨‍🔧 Assigned To:** "
                            f"{assigned_department}"
                        )

                        st.write(
                            "**📌 Status:** Pending"
                        )

                    st.divider()

                    st.subheader(
                        "Complaint Timeline"
                    )

                    try:

                        created_obj = datetime.strptime(
                            created_datetime,
                            "%d-%m-%Y %I:%M:%S %p"
                        )

                        display_date = (
                            created_obj.strftime(
                                "%d-%m-%Y"
                            )
                        )

                        display_time = (
                            created_obj.strftime(
                                "%I:%M:%S %p"
                            )
                        )

                    except Exception:

                        display_date = created_datetime
                        display_time = "-"

                    t1, t2 = st.columns(2)

                    with t1:

                        st.metric(
                            "Created Date",
                            display_date
                        )

                    with t2:

                        st.metric(
                            "Created Time",
                            display_time
                        )

                except Exception as e:

                    st.error(
                        "❌ Unable to submit complaint."
                    )

                    st.exception(e)

    # ========================================================
    # MY COMPLAINTS
    # ========================================================

    elif student_page == "📋 My Complaints":

        st.title(
            "📋 My Complaints"
        )

        st.caption(
            "Track and manage the complaints submitted "
            "from your account."
        )

        st.divider()

        complaints = get_student_complaints(
            student_id
        )

        if complaints.empty:

            st.info(
                "📭 You haven't submitted any complaints yet."
            )

        else:

            display_df = prepare_display_data(
                complaints
            )

            display_df = display_df[
                [
                    "complaint_id",
                    "complaint_text",
                    "hostel",
                    "department",
                    "floor",
                    "wing",
                    "location",
                    "category",
                    "priority",
                    "assigned_department",
                    "status",
                    "Created Date",
                    "Created Time",
                    "Resolved Date",
                    "Resolved Time",
                    "resolution_days"
                ]
            ]

            display_df.columns = [
                "Complaint ID",
                "Complaint",
                "Hostel",
                "Department",
                "Floor",
                "Wing",
                "Location",
                "Category",
                "Priority",
                "Assigned Department",
                "Status",
                "Created Date",
                "Created Time",
                "Resolved Date",
                "Resolved Time",
                "Resolution Days"
            ]

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            st.subheader(
                "🔎 Complaint Details"
            )

            complaint_ids = (
                complaints[
                    "complaint_id"
                ]
                .tolist()
            )

            selected_id = st.selectbox(
                "Select a complaint",
                complaint_ids,
                key="student_selected_complaint"
            )

            selected = complaints[
                complaints["complaint_id"]
                ==
                selected_id
            ]

            if not selected.empty:

                row = selected.iloc[0]

                st.info(
                    f"**Complaint ID:** "
                    f"{row['complaint_id']}\n\n"
                    f"**Complaint:** "
                    f"{row['complaint_text']}\n\n"
                    f"**Hostel:** "
                    f"{row['hostel']}\n\n"
                    f"**Location:** "
                    f"{row['location']}\n\n"
                    f"**Category:** "
                    f"{row['category']}\n\n"
                    f"**Priority:** "
                    f"{row['priority']}\n\n"
                    f"**Status:** "
                    f"{row['status']}\n\n"
                    f"**Assigned Department:** "
                    f"{row['assigned_department']}"
                )

                st.divider()

                # ====================================================
                # STUDENT STATUS UPDATE
                # ====================================================

                st.subheader(
                    "🔄 Update Complaint Status"
                )

                st.caption(
                    "You can update the status of your own complaint."
                )

                current_status = row["status"]

                status_options = [
                    "Pending",
                    "In Progress",
                    "Resolved"
                ]

                selected_status = st.selectbox(
                    "Select New Status",
                    status_options,
                    index=status_options.index(
                        current_status
                    )
                    if current_status in status_options
                    else 0,
                    key="student_new_status"
                )

                if st.button(
                    "🔄 Update Status",
                    type="primary",
                    use_container_width=True,
                    key="student_update_status"
                ):

                    if selected_status == current_status:

                        st.info(
                            f"Complaint is already marked as "
                            f"**{current_status}**."
                        )

                    else:

                        success = update_status(
                            selected_id,
                            selected_status,
                            student_id
                        )

                        if success:

                            st.success(
                                f"✅ {selected_id} updated to "
                                f"**{selected_status}**."
                            )

                            st.rerun()

                        else:

                            st.error(
                                "❌ Complaint could not be updated."
                            )

                st.divider()

                # ====================================================
                # STUDENT DELETE COMPLAINT
                # ====================================================

                st.subheader(
                    "🗑️ Delete Complaint"
                )

                st.warning(
                    "Deleting a complaint permanently removes "
                    "it from your complaint history."
                )

                if st.button(
                    "🗑️ Delete Selected Complaint",
                    use_container_width=True,
                    key="student_delete_button"
                ):

                    st.session_state[
                        "confirm_delete_one"
                    ] = True

                    st.session_state[
                        "delete_target"
                    ] = selected_id

                # ====================================================
                # DELETE CONFIRMATION
                # ====================================================

                if st.session_state.get(
                    "confirm_delete_one",
                    False
                ):

                    target = st.session_state.get(
                        "delete_target"
                    )

                    st.error(
                        f"⚠️ Are you sure you want to permanently "
                        f"delete **{target}**?"
                    )

                    c1, c2 = st.columns(2)

                    with c1:

                        if st.button(
                            "❌ Cancel",
                            use_container_width=True,
                            key="student_cancel_delete"
                        ):

                            st.session_state[
                                "confirm_delete_one"
                            ] = False

                            st.session_state[
                                "delete_target"
                            ] = None

                            st.rerun()

                    with c2:

                        if st.button(
                            "✅ Yes, Delete",
                            type="primary",
                            use_container_width=True,
                            key="student_confirm_delete"
                        ):

                            deleted = delete_student_complaint(
                                target,
                                student_id
                            )

                            st.session_state[
                                "confirm_delete_one"
                            ] = False

                            st.session_state[
                                "delete_target"
                            ] = None

                            if deleted:

                                st.success(
                                    f"✅ {target} deleted successfully."
                                )

                            else:

                                st.warning(
                                    "Complaint was not found."
                                )

                            st.rerun()


# ============================================================
# ADMIN APPLICATION
# ============================================================

elif st.session_state["user_type"] == "admin":

    # ========================================================
    # ADMIN SIDEBAR
    # ========================================================

    st.sidebar.title(
        "🏠 HostelHelp AI"
    )

    st.sidebar.caption(
        "Administrator Portal"
    )

    st.sidebar.divider()

    st.sidebar.success(
        "🟢 Admin Logged In"
    )

    st.sidebar.divider()

    admin_page = st.sidebar.radio(
        "MAIN MENU",
        [
            "🏠 Dashboard",
            "📋 Complaints",
            "📊 Analytics"
        ]
    )

    st.sidebar.divider()

    st.sidebar.write(
        "🤖 TF-IDF + LinearSVC"
    )

    st.sidebar.write(
        "🗄️ SQLite Database"
    )

    st.sidebar.write(
        "📁 Dataset Connected"
    )

    st.sidebar.divider()

    if st.sidebar.button(
        "🚪 Logout",
        use_container_width=True
    ):

        logout()

    # ========================================================
    # ADMIN DASHBOARD
    # ========================================================

    if admin_page == "🏠 Dashboard":

        st.title(
            "🏠 HostelHelp AI"
        )

        st.caption(
            "Administrator Dashboard"
        )

        st.write(
            f"📅 {datetime.now().strftime('%A, %d %B %Y')}"
        )

        st.divider()

        complaints = get_complaints()

        total = len(complaints)

        pending = len(
            complaints[
                complaints["status"] == "Pending"
            ]
        )

        in_progress = len(
            complaints[
                complaints["status"] == "In Progress"
            ]
        )

        resolved = len(
            complaints[
                complaints["status"] == "Resolved"
            ]
        )

        k1, k2, k3, k4 = st.columns(4)

        with k1:

            st.metric(
                "Total Complaints",
                total
            )

        with k2:

            st.metric(
                "🟡 Pending",
                pending
            )

        with k3:

            st.metric(
                "🔵 In Progress",
                in_progress
            )

        with k4:

            st.metric(
                "🟢 Resolved",
                resolved
            )

        st.divider()

        if complaints.empty:

            st.info(
                "📭 No live complaints yet."
            )

            st.write(
                "Once students submit complaints, "
                "live dashboard analytics will appear here."
            )

        else:

            st.subheader(
                "📋 Recent Complaints"
            )

            st.caption(
                "Latest complaints submitted by students."
            )

            recent = prepare_display_data(
                complaints.head(8)
            )

            recent = recent[
                [
                    "complaint_id",
                    "student_name",
                    "department",
                    "complaint_text",
                    "hostel",
                    "location",
                    "category",
                    "priority",
                    "status",
                    "Created Date",
                    "Created Time"
                ]
            ]

            recent.columns = [
                "Complaint ID",
                "Student",
                "Department",
                "Complaint",
                "Hostel",
                "Location",
                "Category",
                "Priority",
                "Status",
                "Created Date",
                "Created Time"
            ]

            st.dataframe(
                recent,
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            st.subheader(
                "📊 Complaint Overview"
            )

            o1, o2 = st.columns(2)

            with o1:

                st.markdown(
                    "#### 🧰 Complaints by Category"
                )

                category_data = (
                    complaints[
                        "category"
                    ]
                    .value_counts()
                )

                st.bar_chart(
                    category_data,
                    height=300
                )

            with o2:

                st.markdown(
                    "#### 🚨 Complaints by Priority"
                )

                priority_data = (
                    complaints[
                        "priority"
                    ]
                    .value_counts()
                )

                st.bar_chart(
                    priority_data,
                    height=300
                )

            st.divider()

            st.subheader(
                "🏠 Hostel Performance"
            )

            hostel_data = (
                complaints[
                    "hostel"
                ]
                .value_counts()
            )

            st.bar_chart(
                hostel_data,
                height=320
            )

            st.divider()

            st.subheader(
                "🚨 Priority Alerts"
            )

            high_priority = complaints[
                complaints["priority"] == "High"
            ]

            if high_priority.empty:

                st.success(
                    "✅ No high-priority complaints."
                )

            else:

                st.warning(
                    f"⚠️ {len(high_priority)} "
                    "high-priority complaint(s) require attention."
                )

                alert_df = prepare_display_data(
                    high_priority.head(5)
                )

                alert_df = alert_df[
                    [
                        "complaint_id",
                        "student_name",
                        "hostel",
                        "location",
                        "category",
                        "priority",
                        "status",
                        "Created Date",
                        "Created Time"
                    ]
                ]

                alert_df.columns = [
                    "Complaint ID",
                    "Student",
                    "Hostel",
                    "Location",
                    "Category",
                    "Priority",
                    "Status",
                    "Created Date",
                    "Created Time"
                ]

                st.dataframe(
                    alert_df,
                    use_container_width=True,
                    hide_index=True
                )

    # ========================================================
    # ADMIN COMPLAINTS
    # ========================================================

    elif admin_page == "📋 Complaints":

        st.title(
            "📋 Complaint Monitoring"
        )

        st.caption(
            "View and monitor complaints submitted by students."
        )

        st.divider()

        complaints = get_complaints()

        if complaints.empty:

            st.info(
                "📭 No live complaints available."
            )

        else:

            st.subheader(
                "🔎 Search Complaints"
            )

            search = st.text_input(
                "Search",
                placeholder=(
                    "Search ID, student, complaint, "
                    "hostel, location or category..."
                ),
                label_visibility="collapsed"
            )

            filtered = complaints.copy()

            if search.strip():

                query = search.strip().lower()

                mask = (
                    filtered
                    .astype(str)
                    .apply(
                        lambda col:
                        col.str.lower()
                        .str.contains(
                            query,
                            na=False
                        )
                    )
                    .any(axis=1)
                )

                filtered = filtered[
                    mask
                ]

            st.subheader(
                "🎯 Filters"
            )

            f1, f2, f3, f4 = st.columns(4)

            with f1:

                status_filter = st.selectbox(
                    "Status",
                    ["All"] +
                    sorted(
                        complaints[
                            "status"
                        ]
                        .dropna()
                        .unique()
                        .tolist()
                    )
                )

            with f2:

                priority_filter = st.selectbox(
                    "Priority",
                    ["All"] +
                    sorted(
                        complaints[
                            "priority"
                        ]
                        .dropna()
                        .unique()
                        .tolist()
                    )
                )

            with f3:

                category_filter = st.selectbox(
                    "Category",
                    ["All"] +
                    sorted(
                        complaints[
                            "category"
                        ]
                        .dropna()
                        .unique()
                        .tolist()
                    )
                )

            with f4:

                hostel_filter = st.selectbox(
                    "Hostel",
                    ["All"] +
                    sorted(
                        complaints[
                            "hostel"
                        ]
                        .dropna()
                        .unique()
                        .tolist()
                    )
                )

            if status_filter != "All":

                filtered = filtered[
                    filtered["status"]
                    ==
                    status_filter
                ]

            if priority_filter != "All":

                filtered = filtered[
                    filtered["priority"]
                    ==
                    priority_filter
                ]

            if category_filter != "All":

                filtered = filtered[
                    filtered["category"]
                    ==
                    category_filter
                ]

            if hostel_filter != "All":

                filtered = filtered[
                    filtered["hostel"]
                    ==
                    hostel_filter
                ]

            st.divider()

            st.write(
                f"### {len(filtered)} complaint(s) found"
            )

            if not filtered.empty:

                display_df = prepare_display_data(
                    filtered
                )

                display_df = display_df[
                    [
                        "complaint_id",
                        "student_name",
                        "student_email",
                        "complaint_text",
                        "hostel",
                        "department",
                        "floor",
                        "wing",
                        "location",
                        "category",
                        "priority",
                        "assigned_department",
                        "status",
                        "Created Date",
                        "Created Time",
                        "Resolved Date",
                        "Resolved Time",
                        "resolution_days"
                    ]
                ]

                display_df.columns = [
                    "Complaint ID",
                    "Student",
                    "Email",
                    "Complaint",
                    "Hostel",
                    "Department",
                    "Floor",
                    "Wing",
                    "Location",
                    "Category",
                    "Priority",
                    "Assigned Department",
                    "Status",
                    "Created Date",
                    "Created Time",
                    "Resolved Date",
                    "Resolved Time",
                    "Resolution Days"
                ]

                st.dataframe(
                    display_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.divider()

                st.info(
                    "ℹ️ Complaint status and deletion are "
                    "managed from the student's portal."
                )

            else:

                st.warning(
                    "No complaints match the selected filters."
                )

    # ========================================================
    # ADMIN ANALYTICS
    # ========================================================

    elif admin_page == "📊 Analytics":

        st.title(
            "📊 Analytics & Reports"
        )

        st.caption(
            "Analytics generated from live complaints."
        )

        st.divider()

        complaints = get_complaints()

        if complaints.empty:

            st.info(
                "📭 Not enough live complaint data yet."
            )

            st.write(
                "Students need to submit complaints "
                "before analytics can be generated."
            )

        else:

            total = len(complaints)

            pending = len(
                complaints[
                    complaints["status"] == "Pending"
                ]
            )

            in_progress = len(
                complaints[
                    complaints["status"] == "In Progress"
                ]
            )

            resolved = len(
                complaints[
                    complaints["status"] == "Resolved"
                ]
            )

            a1, a2, a3, a4 = st.columns(4)

            with a1:

                st.metric(
                    "Total",
                    total
                )

            with a2:

                st.metric(
                    "Pending",
                    pending
                )

            with a3:

                st.metric(
                    "In Progress",
                    in_progress
                )

            with a4:

                st.metric(
                    "Resolved",
                    resolved
                )

            st.divider()

            st.subheader(
                "🧰 Category Analysis"
            )

            st.bar_chart(
                complaints[
                    "category"
                ].value_counts(),
                height=350
            )

            st.divider()

            st.subheader(
                "🚨 Priority Analysis"
            )

            st.bar_chart(
                complaints[
                    "priority"
                ].value_counts(),
                height=350
            )

            st.divider()

            st.subheader(
                "🏠 Hostel-wise Analysis"
            )

            st.bar_chart(
                complaints[
                    "hostel"
                ].value_counts(),
                height=350
            )

            st.divider()

            st.subheader(
                "🎓 Department-wise Analysis"
            )

            st.bar_chart(
                complaints[
                    "department"
                ].value_counts(),
                height=350
            )

            st.divider()

            st.subheader(
                "🏢 Floor-wise Analysis"
            )

            st.bar_chart(
                complaints[
                    "floor"
                ].value_counts(),
                height=350
            )

            st.divider()

            st.subheader(
                "📌 Status Analysis"
            )

            st.bar_chart(
                complaints[
                    "status"
                ].value_counts(),
                height=350
            )

            st.divider()

            st.subheader(
                "⏱️ Resolution Performance"
            )

            resolved_df = complaints[
                complaints[
                    "resolution_days"
                ].notna()
            ]

            if resolved_df.empty:

                st.info(
                    "No complaints have been resolved yet."
                )

            else:

                average_days = (
                    resolved_df[
                        "resolution_days"
                    ]
                    .mean()
                )

                fastest = (
                    resolved_df[
                        "resolution_days"
                    ]
                    .min()
                )

                slowest = (
                    resolved_df[
                        "resolution_days"
                    ]
                    .max()
                )

                r1, r2, r3 = st.columns(3)

                with r1:

                    st.metric(
                        "Resolved",
                        len(resolved_df)
                    )

                with r2:

                    st.metric(
                        "Average Resolution",
                        f"{average_days:.2f} days"
                    )

                with r3:

                    st.metric(
                        "Fastest",
                        f"{fastest:.2f} days"
                    )

                st.info(
                    f"Slowest resolution: "
                    f"**{slowest:.2f} days**"
                )

            st.divider()

            with st.expander(
                "🔍 View Complete Live Database"
            ):

                display_all = prepare_display_data(
                    complaints
                )

                st.dataframe(
                    display_all,
                    use_container_width=True,
                    hide_index=True
                )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "🏠 HostelHelp AI  |  AI-powered Hostel Complaint Management"
)

st.caption(
    "TF-IDF + LinearSVC • SQLite • Streamlit"
)