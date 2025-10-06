import streamlit as st
import pandas as pd
# Import the custom analysis functions
from sentiment_analyzer import get_property_worthiness, get_average_score
# Import price prediction functions
from price_predictor import predict_price, REQUIRED_FEATURES 
import time 

# --- MONGODB IMPORTS ---
from pymongo import MongoClient
from bson.objectid import ObjectId 

# =================================================================
# CONFIGURATION - FINALIZED WITH YOUR DATA STRUCTURE
# =================================================================

# Your MONGODB_URI
MONGO_URI = "mongodb+srv://Sufyan:Sufyan4541@cluster0.fqxg7wu.mongodb.net/Sufyan?retryWrites=true&w=majority&appName=Cluster0"
# Your DATABASE_NAME
DATABASE_NAME = "Sufyan"

# *** FINALIZED COLLECTION AND FIELD NAMES ***
PROPERTIES_COLLECTION = "properties" 
COMMENTS_COLLECTION = "reviews"   
PROPERTY_ID_FIELD = "property"    # Field in REVIEWS linking back to PROPERTY
COMMENT_TEXT_FIELD = "comment"    # Field in REVIEWS containing the text

# --- HARDCODED GEOLOCATION LOOKUP TABLE ---
# NOTE: Restructured to group sectors by City for dependent dropdown filtering.
SECTOR_COORDINATES = {
    # Default selection ensures proper validation check
    'Select City': {
        'Select Sector': {'lat': 33.6844, 'lon': 73.0479, 'province': 'Punjab'}
    },
    
    'Islamabad': {
        'E-11/1': {'lat': 33.7040, 'lon': 72.9690, 'province': 'Islamabad Capital Territory'},
        'F-10/2': {'lat': 33.7000, 'lon': 73.0400, 'province': 'Islamabad Capital Territory'},
        'G-13/4': {'lat': 33.6500, 'lon': 72.9600, 'province': 'Islamabad Capital Territory'},
        'I-8/3': {'lat': 33.6675, 'lon': 73.0805, 'province': 'Islamabad Capital Territory'},
    },
    
    'Lahore': {
        'DHA Phase V': {'lat': 31.4700, 'lon': 74.3700, 'province': 'Punjab'},
        'Johar Town': {'lat': 31.4600, 'lon': 74.2700, 'province': 'Punjab'},
        'Model Town': {'lat': 31.4900, 'lon': 74.3200, 'province': 'Punjab'},
    },
    
    'Karachi': {
        'Defence View': {'lat': 24.8300, 'lon': 67.0700, 'province': 'Sindh'},
        'Gulshan-e-Iqbal': {'lat': 24.9100, 'lon': 67.0900, 'province': 'Sindh'},
        'Clifton Block 2': {'lat': 24.8100, 'lon': 67.0200, 'province': 'Sindh'},
    },
    
    'Rawalpindi': {
        'Bahria Town Phase 8': {'lat': 33.5284, 'lon': 73.0805, 'province': 'Punjab'},
        'Chaklala Scheme III': {'lat': 33.6339, 'lon': 73.0722, 'province': 'Punjab'},
    }
}

# =================================================================
# GLOBAL HELPER FUNCTION (for Price Formatting in PKR)
# =================================================================
def format_price(price):
    """Formats a number as Pakistani Rupees (Crore/Lac/Thousands)."""
    try:
        price = float(price)
    except (ValueError, TypeError):
        return str(price)

    if price >= 10000000:
        return f"Rs. {price / 10000000:.2f} Crore"
    elif price >= 100000:
        return f"Rs. {price / 100000:.2f} Lac"
    else:
        return f"Rs. {price:,.0f}"

# =================================================================
# DATA INTEGRATION FUNCTION (FETCHES FROM MONGODB)
# =================================================================

@st.cache_data
def fetch_property_data():
    """
    Connects to MongoDB, retrieves all properties, fetches associated 
    comments, and formats the data for the sentiment analysis.
    """
    try:
        # Connect to MongoDB
        client = MongoClient(MONGO_URI)
        db = client[DATABASE_NAME]
        
        properties_collection = db[PROPERTIES_COLLECTION]
        comments_collection = db[COMMENTS_COLLECTION]
        
        # 1. Fetch all properties
        properties_cursor = properties_collection.find({})
        property_list = list(properties_cursor)
        
        if not property_list:
            client.close()
            return []

        # 2. Fetch all comments and group them by property_id
        all_comments = comments_collection.find({})
        
        comments_by_property = {}
        for comment in all_comments:
            property_id = comment.get(PROPERTY_ID_FIELD) 
            comment_text = comment.get(COMMENT_TEXT_FIELD)
            
            if property_id:
                property_id_str = str(property_id) 
            else:
                continue

            if property_id_str and comment_text and isinstance(comment_text, str):
                if property_id_str not in comments_by_property:
                    comments_by_property[property_id_str] = []
                comments_by_property[property_id_str].append(comment_text)

        # 3. Combine properties and comments into the final required structure
        final_property_data = []
        for prop in property_list:
            prop_id_str = str(prop['_id']) 
            
            # --- Property Name Extraction and STRING SAFETY FIX ---
            property_name = prop.get('title')
            if not property_name:
                 property_name = prop.get('address')
            if not property_name:
                property_name = prop.get('name', f'Property {prop_id_str[:4]}') 

            # CRITICAL: Ensure property_name is a string for the search filter
            if not isinstance(property_name, str):
                property_name = str(property_name)
            
            formatted_location = ""
            
            final_property_data.append({
                "id": prop_id_str, 
                "name": property_name, 
                "location": formatted_location, 
                "price": prop.get('price', 'N/A'),
                "comments": comments_by_property.get(prop_id_str, [])
            })
            
        client.close()
        return final_property_data

    except Exception as e:
        st.error(f"Error connecting to MongoDB or fetching data: {e}")
        return []

# =================================================================
# PRICE PREDICTION FORM FUNCTION
# =================================================================

def show_prediction_form():
    """Renders the interactive price prediction form."""
    st.subheader("💰 Property Price Valuation Tool")
    st.markdown("Enter property details to get an estimated price based on our ML model.")

    # --- Define Feature Options ---
    CITY_OPTIONS = list(SECTOR_COORDINATES.keys())
    AREA_UNIT_OPTIONS = ['Marla', 'Kanal', 'Square Feet']

    # --- GEOGRAPHICAL INPUTS (DEPENDENT DROPDOWNS - MOVED OUTSIDE FORM) ---
    st.markdown("**Location Details**")
    city_col, sector_col = st.columns(2)
    
    with city_col:
        # City selection drives the Sector dropdown. This MUST be outside the form to trigger re-runs.
        city = st.selectbox("City", CITY_OPTIONS, index=0, key='city_select') 
        
    # Determine the sector options based on the selected city
    # This calculation runs every time the script reruns (i.e., when city changes)
    sector_options_dict = SECTOR_COORDINATES.get(city, SECTOR_COORDINATES['Select City'])
    sector_options = list(sector_options_dict.keys())
        
    with sector_col:
        # The sector dropdown now correctly reflects the options based on the current 'city' state.
        selected_sector_key = st.selectbox("Sector/Block Name", sector_options, index=0, key='sector_select') 
        
    # --- NUMERICAL INPUTS (INSIDE THE FORM) ---
    with st.form("price_prediction_form"):
        st.markdown("**Property Dimensions**")
        col1, col2 = st.columns(2)
        
        with col1:
            bedrooms = st.number_input("Bedrooms", min_value=1, max_value=15, value=3, step=1)
            bathrooms = st.number_input("Bathrooms", min_value=1, max_value=15, value=2, step=1)
            
        with col2:
            area_value = st.number_input("Area Size", min_value=5.0, value=100.0, step=5.0)
            area_unit = st.selectbox("Area Unit", AREA_UNIT_OPTIONS)

        # The 'city' and 'selected_sector_key' variables (defined outside the form) 
        # are available here for the submission logic.
            
        submitted = st.form_submit_button("Get Price Prediction", type="primary")

        if submitted:
            # Check for default "Select City" or "Select Sector"
            if city == 'Select City' or selected_sector_key == 'Select Sector':
                st.warning("🚨 Please select a specific City AND Sector/Block Name to proceed with prediction.")
                return

            # --- LOOKUP COORDINATES AND PROVINCE ---
            # Use both city and sector key to get the precise, validated location data
            location_data = SECTOR_COORDINATES[city][selected_sector_key]
            
            latitude = location_data['lat']
            longitude = location_data['lon']
            # The model requires 'sector', which we map from the lookup table's 'province'
            sector = location_data['province'] 
            
            # Package the inputs
            input_data = {
                'latitude': latitude,
                'longitude': longitude,
                'bathrooms': bathrooms,
                'area_value': area_value,
                'bedrooms': bedrooms,
                'city': city,
                'sector': sector, 
                'purpose': 'For Sale', # Fixed value
                'area_unit': area_unit
            }
            
            # Get the prediction
            with st.spinner("Calculating valuation..."):
                predicted_price_value = predict_price(input_data)
            
            # Display result
            if predicted_price_value > 0:
                formatted_price_str = format_price(predicted_price_value)

                st.markdown("---")
                st.success("✅ Prediction Complete! Coordinates based on selected sector are used.")
                st.balloons()
                
                st.markdown(
                    f"""
                    <div style="padding: 15px; border: 2px solid #3CB371; border-radius: 8px; background-color: #F0FFF0;">
                        <h4 style="color: #3CB371; text-align: center; margin-bottom: 0px;">
                            Estimated Market Value ({selected_sector_key}, {city}):
                        </h4>
                        <h2 style="text-align: center; margin-top: 5px;">
                            {formatted_price_str}
                        </h2>
                    </div>
                    """, 
                    unsafe_allow_html=True
                )
            else:
                # Error message is already displayed by price_predictor.py
                st.warning("Prediction could not be generated. Please review the error message above.")


# =================================================================
# MAIN APPLICATION FLOW (DASHBOARD)
# =================================================================

st.set_page_config(layout="wide", page_title="Property Listings Dashboard")
st.title("🏡 Property Listings with Sentiment Analysis")

# --- EXPANDER FOR PRICE PREDICTION FORM ---
with st.expander("💲 Launch Property Price Valuation Tool", expanded=False):
    show_prediction_form()

st.markdown("---")


# --- Controls for Refresh (Manual Only) ---
col_dash_1, col_dash_2 = st.columns([1, 4])
with col_dash_1:
    if st.button("🔄 Refresh Data", help="Fetch the latest data from MongoDB"):
        st.cache_data.clear()
        st.rerun()

st.markdown("---")

# Fetch data using the cached function
with st.spinner('Connecting to MongoDB and fetching property data...'):
    property_data_list = fetch_property_data()

if not property_data_list:
    st.warning("No property data found or failed to connect to the database. Please ensure your MongoDB URI, collection names, and field names are correct.")
    st.stop()

# --- Search/Filter Bar ---
search_term = st.text_input("🔍 Search Properties by Name", "")
st.markdown("---")

st.markdown(f"Displaying **{len(property_data_list)}** property listings. The **Worthiness Verdict** is calculated live based on all current user comments.")


# 1. Filter the property list based on the search term
if search_term:
    search_term_lower = search_term.lower()
    filtered_property_list = [
        p for p in property_data_list 
        if search_term_lower in p['name'].lower()
    ]
    if not filtered_property_list:
        st.info(f"No properties found matching '{search_term}'. Showing all listings.")
        filtered_property_list = property_data_list 
else:
    filtered_property_list = property_data_list


# Display each property card
for property_data in filtered_property_list:
    
    # 1. Calculate the sentiment verdict using the imported function
    verdict, emoji = get_property_worthiness(property_data["comments"])
    average_score = get_average_score(property_data["comments"])
    
    # 2. Format price using the dedicated helper function
    price_val = property_data['price']
    formatted_price = format_price(price_val) 
        
    # 3. Display the property card
    col_main, col_verdict = st.columns([3, 1])

    with col_main:
        st.subheader(property_data['name'])
        
        st.markdown(f"**Price:** {formatted_price} | **Comments:** {len(property_data['comments'])} reviews")
        
        # Display the comments section (accordion is clean)
        with st.expander("View All Comments"):
            if not property_data['comments']:
                st.info("No reviews available for this property.")
            else:
                for comment in property_data['comments']:
                    score = get_average_score([comment]) 
                    
                    if score > 0.1:
                        st.success(f"**Positive:** *{comment}*")
                    elif score < -0.1:
                        st.error(f"**Negative:** *{comment}*")
                    else:
                        st.info(f"**Neutral:** *{comment}*")

    with col_verdict:
        # 4. Display the sentiment analysis result prominently
        st.metric(
            label=f"Worthiness Verdict",
            value=f"{emoji} {verdict}",
            delta=f"Avg Score: {average_score:.3f}"
        )
        st.markdown(f"<br><br>", unsafe_allow_html=True) # Spacer
        
    st.markdown("---")
''