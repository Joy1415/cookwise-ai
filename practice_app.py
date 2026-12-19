import streamlit as st

print("脚本运行了一次.")
st.title("CookWise练习")

dish =st.text_input("请输入你想吃的菜品、分类或难度，例如：推荐几个简单的素菜")
clicked = st.button("提交")

if clicked:
    if dish:
        st.write("你输入的是：", dish)
    else:
         st.write("请输入你想吃的菜品、分类或难度，例如：推荐几个简单的素菜")



