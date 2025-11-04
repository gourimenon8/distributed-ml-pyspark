import streamlit as st
from pyspark.ml import PipelineModel
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.sql import SparkSession
from pyspark.ml.clustering import KMeansModel
import pyspark.sql.functions as F


spark = SparkSession.builder.appName("Video Game Sales").getOrCreate()

games = spark.read.csv('games_cleaned.csv', header=True, inferSchema=True)
# drop colu


st.title("Video Game Sales Analysis and Prediction")
st.sidebar.header("Interactive Options")


option = st.sidebar.selectbox(
    "Choose a Feature",
    ["View Dataset",  "Predict Total Sales (Random Forest)", "Cluster Analysis (K-Means)","Explore Dataset"]
)

if option == "View Dataset":
    st.subheader("Dataset Overview")
    num_rows = st.sidebar.slider("Number of rows to display:", 5, 100, 10)
    st.dataframe(games.limit(num_rows).toPandas())

  

elif option == "Cluster Analysis (K-Means)":
    st.subheader("K-Means Clustering Analysis")

    model_path = "kmeans_model"  
    kmeans_model = KMeansModel.load(model_path)
    st.subheader("K-Means Clustering Analysis Feedback")


    categorical_cols = ['console', 'genre', 'publisher', 'dev_country', 'dev_region']
    numerical_cols = ['critic_score', 'other_sales', 'na_sales', 'jp_sales', 'total_sales']

    indexers = [StringIndexer(inputCol=col, outputCol=col + "_index", handleInvalid='keep') for col in categorical_cols]
    for indexer in indexers:
        games = indexer.fit(games).transform(games)
    assembler_inputs = [col + "_index" for col in categorical_cols] + numerical_cols
    assembler = VectorAssembler(inputCols=assembler_inputs, outputCol="features")
    games = assembler.transform(games)

    transformed_data = kmeans_model.transform(games)
    cluster_data = transformed_data.select("title", "console", "genre", "developer", "prediction").toPandas()
    cluster_counts = cluster_data["prediction"].value_counts()
    
    st.write("Cluster Distribution:")
    st.bar_chart(cluster_counts)
    
    st.write("Filter by Cluster:")
    selected_cluster = st.selectbox("Select Cluster:", cluster_data["prediction"].unique())
    filtered_data = cluster_data[cluster_data["prediction"] == selected_cluster]
    st.dataframe(filtered_data)


elif option == "Predict Total Sales (Random Forest)":
    st.subheader("Random Forest Sales Prediction")
    rf_model_path = "rf_model" 
    rf_model = PipelineModel.load(rf_model_path)

    console = st.text_input("Console (e.g., Xbox, PlayStation, etc.)", "Xbox")
    genre = st.text_input("Genre (e.g., Action, Adventure, etc.)", "Action")
    publisher = st.text_input("Publisher (e.g., EA, Ubisoft, etc.)", "EA")
    dev_country = st.text_input("Developer Country (e.g., USA, Japan, etc.)", "USA")
    dev_region = st.text_input("Developer Region (e.g., NA, JP, PAL, etc.)", "NA")
    st.write("Provide the following inputs:")
    critic_score = st.number_input("Critic Score", 0.0, 100.0, step=0.1)
    other_sales = st.number_input("Other Sales (in millions)", 0.0, 100.0, step=0.1)
    na_sales = st.number_input("North America Sales (in millions)", 0.0, 100.0, step=0.1)
    jp_sales = st.number_input("Japan Sales (in millions)", 0.0, 100.0, step=0.1)

    if st.button("Predict"):
        input_data = spark.createDataFrame(
            [(critic_score, other_sales, na_sales, jp_sales, console, genre, publisher, dev_country, dev_region)],
            ["critic_score", "other_sales", "na_sales", "jp_sales", "console", "genre", "publisher", "dev_country", "dev_region"]
        )

        prediction = rf_model.transform(input_data).select("prediction").collect()[0][0]
        st.write(f"Predicted Total Sales: {prediction:.2f} million units")

elif option == "Explore Dataset":
    st.subheader("Explore and Filter Dataset")
    
    # Filter by genre or region
    selected_genre = st.multiselect("Select Genre(s):", games.select("genre").distinct().rdd.flatMap(lambda x: x).collect())
    selected_platform = st.multiselect("Select Platform(s):", games.select("console").distinct().rdd.flatMap(lambda x: x).collect())

    filtered_games = games
    if selected_genre:
        filtered_games = filtered_games.filter(F.col("genre").isin(selected_genre))
    if selected_platform:
        filtered_games = filtered_games.filter(F.col("console").isin(selected_platform))


    
    st.write("Filtered Games:")
    st.dataframe(filtered_games.limit(100).toPandas())
