import streamlit as st
import preprocessor,helper
import matplotlib.pyplot as plt
import seaborn as sns

st.sidebar.title("Whatsapp Chat Analyzer")

uploaded_file = st.sidebar.file_uploader("Choose a file")
if uploaded_file is not None:
    bytes_data = uploaded_file.getvalue()
    data = bytes_data.decode("utf-8")
    df = preprocessor.preprocessor(data)


    #fetch unique users
    user_list= df['user'].unique().tolist()
    if 'group_notification' in user_list:
        user_list.remove('group_notification')
    user_list.sort()
    user_list.insert(0,"Overall")

    selected_user = st.sidebar.selectbox("Show analysis wrt",user_list)

    num_messages = 0  # default
    words = 0
    num_media_messages = 0
    num_links = 0

    if st.sidebar.button("Analyze"):
        num_messages, words , num_media_messages , num_links = helper.fetch_stats(selected_user, df)

    col1,col2,col3,col4 = st.columns(4)
    st.title("Top Statistics")

    with col1:
        st.header("Total Messages")
        st.title(f"{num_messages}")

    with col2:
            st.header("Total Words")
            st.title(f"{words}")

    with col3:
        st.header("Total Media Messages")
        st.title(f"{num_media_messages}")

    with col4:
        st.header("Total links Messages")
        st.title(f"{num_links}")


    st.title("Monthly Timely")
    timeline = helper.monthly_timeline(selected_user,df)
    fig,ax = plt.subplots()
    ax.plot(timeline['time'],timeline['message'],color= 'green')
    plt.xticks(rotation='vertical')
    st.pyplot(fig)

    st.title("Daily Message")
    timeline = helper.daily_message(selected_user, df)
    fig, ax = plt.subplots()
    ax.plot(timeline['time'], timeline['message'], color='green')
    plt.xticks(rotation='vertical')
    st.pyplot(fig)


    st.title('Activity Map')
    col1,col2 = st.columns(2)

    with col1:
        st.header("Most busy day")
        busy_day = helper.week_activity_map(selected_user, df)
        fig,ax = plt.subplots()
        ax.bar(busy_day.index, busy_day.values)
        st.pyplot(fig)

    with col2:
        st.header("Most busy month")
        busy_month = helper.month_activity_map(selected_user, df)
        fig, ax = plt.subplots()
        ax.bar(busy_month.index, busy_month.values,color = 'red')
        plt.xticks(rotation = 'vertical')
        st.pyplot(fig)

    st.title("weekly activity map")
    user_heatmap = helper.activity_heatmap(selected_user, df)
    fig, ax = plt.subplots()
    if not user_heatmap.empty:
        fig, ax = plt.subplots()
        sns.heatmap(user_heatmap, ax=ax)
        st.pyplot(fig)
    else:
        st.warning("Not enough data to display heatmap.")

    if selected_user == "Overall":
        st.header('Most Busy Users')
        x, new_df = helper.most_busy_users(df)

        # make a larger figure
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(x.index, x.values, color='skyblue')
        plt.xticks(rotation=45, ha='right')
        ax.set_ylabel("Number of Messages")
        ax.set_xlabel("User")
        ax.set_title("Top 5 Most Active Users")

        st.pyplot(fig)

        with col2:
            st.dataframe(new_df)


    df_wc = helper.create_wordcloud(selected_user, df)
    fig,ax = plt.subplots()
    ax.imshow(df_wc)
    st.pyplot(fig)


    most_common_df = helper.most_common_words(selected_user,df)

    fig,ax = plt.subplots()
    ax.bar(most_common_df[0],most_common_df[1])
    plt.xticks(rotation='vertical')
    st.title("Most Common Words")
    st.pyplot(fig)

    emoji_df = helper.emoji_helper(selected_user,df)
    st.dataframe(emoji_df)

    emoji_df = helper.emoji_helper(selected_user,df)
    st.title("Emoji Analysis")

    col1,col2 = st.columns(2)

    with col1:
          st.dataframe(emoji_df)
    with col2:
     fig, ax = plt.subplots()
     
    if not emoji_df.empty:
        fig, ax = plt.subplots()

        ax.pie(
            emoji_df.iloc[:, 1].head(),
            labels=emoji_df.iloc[:, 0].head(),
            autopct='%0.2f%%'
        )

        st.pyplot(fig)
    else:
        st.warning("No emoji data available.")

