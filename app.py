import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from datetime import datetime
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from groq import Groq
from dotenv import load_dotenv
import psycopg2
from flask_bcrypt import Bcrypt
from flask_jwt_extended import JWTManager, create_access_token, jwt_required, get_jwt_identity
import json
import warnings
import re 

warnings.filterwarnings("ignore")

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
JWT_SECRET = os.getenv("JWT_SECRET_KEY")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "static", "plots")

os.makedirs(PLOTS_DIR, exist_ok=True)

def get_db_connection():
    return psycopg2.connect(DATABASE_URL)

app = Flask(__name__, static_folder="static")

app.config["JWT_SECRET_KEY"] = JWT_SECRET
bcrypt = Bcrypt(app)
jwt = JWTManager(app)

matplotlib.use('Agg')

CORS(app, resources={r"/*": {
    "origins": ["http://localhost:5500", "http://127.0.0.1:5500", "http://localhost:5501", "http://127.0.0.1:5501"]
}}, supports_credentials=True)


@app.route('/register', methods=['POST'])
def register():
    data = request.get_json(force=True)
    email = data.get("email")
    password = data.get("password")
    if not email or not password:
        return jsonify({"error": "Email and password are required"}), 400
    hashed_password = bcrypt.generate_password_hash(password).decode('utf-8')
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("INSERT INTO users (email, password) VALUES (%s, %s) RETURNING id", (email, hashed_password))
        user_id = cur.fetchone()[0]
        conn.commit()
        cur.close()
        conn.close()
        return jsonify({"message": "User registered successfully", "user_id": user_id}), 201
    except psycopg2.IntegrityError:
        return jsonify({"error": "Email already exists"}), 409
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/login', methods=['POST'])
def login():
    data = request.get_json(force=True)
    email = data.get("email")
    password = data.get("password")
    if not email or not password:
        return jsonify({"error": "Email and password are required"}), 400
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT id, password FROM users WHERE email = %s", (email,))
        user = cur.fetchone()
        cur.close()
        conn.close()
        if user and bcrypt.check_password_hash(user[1], password):
            access_token = create_access_token(identity=str(user[0]))
            return jsonify({"access_token": access_token}), 200
        return jsonify({"error": "Invalid credentials"}), 401
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/plots/<path:filename>', methods=['GET'])
def serve_plot(filename):
    return send_from_directory(PLOTS_DIR, filename)


@app.route('/chat', methods=['POST'])
@jwt_required()
def chat():
    try:
        user_id = int(get_jwt_identity())

        if 'file' not in request.files or 'message' not in request.form:
            return jsonify({"error": "No csv file or message"}), 400

        file = request.files['file']
        user_message = request.form['message']

        try:
            df = pd.read_csv(file)
            if df.shape[1] == 1:
                file.seek(0)
                df = pd.read_csv(file, sep=';')

            df.columns = df.columns.str.strip().str.lower()
            
            for col in df.select_dtypes(include=['object']).columns:
                df[col] = df[col].astype(str).str.strip().str.lower()
                
        except Exception as e:
            return jsonify({"error": f"Couldn't load csv file: {str(e)}"}), 400

        client = Groq(api_key=GROQ_API_KEY)
        prompt = f"""
        Użytkownik wysłał plik CSV z kolumnami: {list(df.columns)}.
        Plik zawiera {len(df)} wierszy.

        Polecenie użytkownika: "{user_message}"

        Twoje zadanie:
        - Przeanalizuj dane i zaproponuj wizualizację.
        - Jeśli użytkownik prosi o konkretne miasto/kategorię, użyj pola "filter".
        - Odpowiedz **tylko w formacie JSON**.

        Format JSON:
        {{
            "x": "nazwa_kolumny_x",
            "y": "nazwa_kolumny_y", // opcjonalne dla histogramu
            "aggregation": "mean", // lub "sum", "count", "median" lub null
            "group_by": "kolumna", // lub null
            "chart_type": "bar", // bar, line, scatter, pie, histogram, box
            "filter": "warunek_pandas_query" // np. "city == 'warszawa'"
        }}

        Nie dodawaj żadnego komentarza. Tylko JSON.
        """

        completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.3-70b-versatile",
        )

        raw_response = completion.choices[0].message.content.strip()

        raw_response = re.sub(r"<think>.*?</think>", "", raw_response, flags=re.DOTALL).strip()
        if raw_response.startswith("```"):
            raw_response = raw_response.strip("`")
            raw_response = raw_response.replace("json", "").strip()
        try:
            ai_response = json.loads(raw_response)
        except json.JSONDecodeError as e:
            return jsonify({"error": "Wrong JSON"}), 500

        x_col = ai_response.get("x")
        y_col = ai_response.get("y")
        agg = ai_response.get("aggregation")
        group_by = ai_response.get("group_by")
        chart_type = ai_response.get("chart_type", "line")
        filter_query = ai_response.get("filter")

        if filter_query:
            try:   
                filtered_df = df.query(filter_query)
                if filtered_df.empty:
                    match = re.search(r"([a-z0-9_]+)\s*==\s*", filter_query)
                    if match:
                        col_name = match.group(1)
                        if col_name in df.columns:
                            unique_vals = df[col_name].unique()[:10]
                            print(f"Available values in the column '{col_name}': {unique_vals}")
                        else:
                            print(f"Column '{col_name}' doesn't exist in the DataFrame")
                    
                    return jsonify({
                        "error": f"Filter '{filter_query}' returned an empty set."
                    }), 400
                df = filtered_df
            except Exception as e:
                return jsonify({"error": f"Wrong filter's syntax: {str(e)}"}), 400

        df_plot = df

        if agg and group_by and chart_type != 'histogram':
            if agg == "mean" and y_col:
                df_plot = df.groupby(group_by)[y_col].mean().reset_index()
            elif agg == "sum" and y_col:
                df_plot = df.groupby(group_by)[y_col].sum().reset_index()
            elif agg == "median" and y_col:
                df_plot = df.groupby(group_by)[y_col].median().reset_index()
            elif agg == "count":
                df_plot = df.groupby(group_by).size().reset_index(name="count")
                y_col = "count"

        plt.close('all') 
        fig, ax = plt.subplots(figsize=(10, 6))

        try:
            if x_col and x_col not in df_plot.columns and x_col != df_plot.index.name:
                raise ValueError(f"Column X '{x_col}' doesn't exist. Available columns: {list(df_plot.columns)}")
            if y_col and y_col not in df_plot.columns and y_col != "count":
                raise ValueError(f"Column Y '{y_col}' doesn't exist. Available columns: {list(df_plot.columns)}")
            
            if chart_type == 'bar':
                df_plot.plot.bar(x=x_col, y=y_col, ax=ax, legend=False)
                if len(df_plot) > 10:
                    plt.xticks(rotation=45, ha='right')

            elif chart_type == 'scatter':
                df_plot.plot.scatter(x=x_col, y=y_col, ax=ax) 

            elif chart_type == 'line':
                df_plot.plot(x=x_col, y=y_col, ax=ax)  

            elif chart_type == 'pie':
                if x_col in df_plot.columns and y_col in df_plot.columns:
                    df_plot.set_index(x_col)[y_col].plot.pie(autopct='%1.1f%%', ax=ax)
                elif y_col in df_plot.columns:
                    df_plot[y_col].plot.pie(autopct='%1.1f%%', ax=ax)

            elif chart_type == 'histogram':
                target_df = df if (agg and group_by) else df_plot
                if x_col in target_df.columns:
                     target_df[x_col].plot.hist(bins=20, ax=ax, edgecolor='black')
                elif y_col in target_df.columns:
                     target_df[y_col].plot.hist(bins=20, ax=ax, edgecolor='black')
                     
            elif chart_type == 'box':
                df_plot.boxplot(column=[y_col], ax=ax)

            else:
                if x_col and y_col:
                    df_plot.plot(x=x_col, y=y_col, ax=ax)

            ax.set_title(f"{user_message}")
            plt.tight_layout()

            filename = f"plot_user_{user_id}_{int(datetime.now().timestamp())}.png"
            filepath = os.path.join(PLOTS_DIR, filename) 
            
            fig.savefig(filepath)
            
            if os.path.exists(filepath):
                print("File saved")
            else:
                print("An error occured while saving the file")

            plt.close(fig)

            conn = get_db_connection()
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO chats (user_id, message, response, image_path) VALUES (%s, %s, %s, %s) RETURNING id",
                (user_id, user_message, json.dumps(ai_response), filename)
            )
            chat_id = cur.fetchone()[0]
            conn.commit()
            cur.close()
            conn.close()
            print(f"✅ Saved in database, Chat ID: {chat_id}")

            return jsonify({
                "response": ai_response,
                "image_path": filename,
                "chat_id": chat_id
            })

        except Exception as e:
            import traceback
            traceback.print_exc() 
            return jsonify({"error": f"Chart generation error: {str(e)}"}), 500
        
    except Exception as e:
        return jsonify({"error": f"Internal server error: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)