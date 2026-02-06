from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# ---------------- Load trained model ----------------
with open("xgb_model.pkl", "rb") as f:
    model = pickle.load(f)

# ---------------- Home page ----------------
@app.route("/", methods=["GET"])
def home():
    return render_template("customer.html")

# ---------------- Prediction ----------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # -------- Read inputs (MATCH HTML name EXACTLY) --------
        Age = int(request.form["Age"])
        Education = int(request.form["Education"])
        Married = int(request.form["Marital_Status"])
        HasKids = int(request.form["Parental_Status"])
        Children = int(request.form["Children"])
        Income = float(request.form["Income"])
        TotalSpending = float(request.form["Total_Spending"])
        DaysAsCustomer = int(request.form["Days_as_Customer"])
        Recency = int(request.form["Recency"])

        Wines = float(request.form["Wines"])
        Fruits = float(request.form["Fruits"])
        Meat = float(request.form["Meat"])
        Fish = float(request.form["Fish"])
        Sweets = float(request.form["Sweets"])
        Gold = float(request.form["Gold"])

        WebPurchases = int(request.form["Web"])
        CatalogPurchases = int(request.form["Catalog"])
        StorePurchases = int(request.form["Store"])
        DiscountPurchases = int(request.form["Discount_Purchases"])
        PromotionsAccepted = int(request.form["Total_Promo"])
        WebVisits = int(request.form["NumWebVisitsMonth"])

        # -------- Feature vector (TRAINING ORDER) --------
        data = [[
            Age, Education, Married, HasKids, Children, Income,
            TotalSpending, DaysAsCustomer, Recency, Wines, Fruits,
            Meat, Fish, Sweets, Gold, WebPurchases,
            CatalogPurchases, StorePurchases, DiscountPurchases,
            PromotionsAccepted, WebVisits
        ]]

        columns = [
            "Age","Education","Married","HasKids","Children","Income",
            "TotalSpending","DaysAsCustomer","Recency","Wines","Fruits",
            "Meat","Fish","Sweets","Gold","WebPurchases",
            "CatalogPurchases","StorePurchases","DiscountPurchases",
            "PromotionsAccepted","WebVisits"
        ]

        df = pd.DataFrame(data, columns=columns)

        # -------- Prediction --------
        cluster = int(model.predict(df)[0])

        cluster_map = {
            0: ("High-Value / VIP Customers",
                "High spenders with strong engagement. Target with premium offers and loyalty programs."),
            1: ("New Customers",
                "Recently onboarded customers. Focus on welcome offers and product discovery."),
            2: ("Occasional Buyers",
                "Moderate activity customers. Encourage repeat purchases with personalized campaigns."),
            3: ("Budget-Conscious Customers",
                "Price-sensitive customers. Best targeted with discounts and value deals.")
        }

        title, desc = cluster_map.get(cluster, ("Unknown Cluster", "No description available"))

        return render_template(
            "customer.html",
            cluster_id=cluster,
            cluster_title=title,
            cluster_desc=desc
        )

    except Exception as e:
        return f"❌ Error occurred: {e}"

if __name__ == "__main__":
    app.run(debug=True)
