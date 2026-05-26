import streamlit as st
import pandas as pd
import joblib  # 모델 불러오기용 (pickle도 가능)

# 1. 모델 및 스케일러 로드 (실제 파일 경로에 맞게 수정 필요)
# lr_model = joblib.load('linear_regression_model.pkl')
# scaler = joblib.load('scaler.pkl')

# 페이지 제목
st.set_page_config(page_title="당뇨병 예측 서비스", layout="wide")
st.title("🩺 당뇨병 발병 위험도 예측")
st.write("사용자의 건강 지표를 입력하면 당뇨 여부와 확률을 예측합니다.")

st.divider()

# 2. 사용자 입력 (사이드바 또는 메인 화면)
st.sidebar.header("📝 건강 지표 입력")

with st.sidebar:
    preg = st.number_input("임신 횟수", min_value=0, value=0, step=1)
    glucose = st.number_input("혈당 (Glucose)", min_value=0.0, value=100.0)
    bp = st.number_input("혈압 (Blood Pressure)", min_value=0.0, value=70.0)
    skin = st.number_input("피부 두께 (Skin Thickness)", min_value=0.0, value=20.0)
    insulin = st.number_input("인슐린 (Insulin)", min_value=0.0, value=80.0)
    bmi = st.number_input("체질량지수 (BMI)", min_value=0.0, value=25.0)
    dpf = st.number_input("당뇨 유전 지수 (DPF)", min_value=0.0, value=0.5)
    age = st.number_input("나이 (Age)", min_value=0, value=30, step=1)

# 3. 데이터 프레임 변환
input_data = pd.DataFrame(
    [[preg, glucose, bp, skin, insulin, bmi, dpf, age]],
    columns=['임신횟수', '혈당', '혈압', '피부 두께', '인슐린', '체질량지수', '당뇨유전지수', '나이']
)

# 4. 파생 변수 계산
input_data['비만위험'] = (input_data['체질량지수'] >= 30).astype(int)
input_data['고혈당'] = (input_data['혈당'] >= 140).astype(int)
input_data['고령'] = (input_data['나이'] >= 50).astype(int)
input_data['대사위험'] = ((input_data['체질량지수'] >= 25).astype(int) + (input_data['혈압'] >= 130).astype(int))

# 입력 데이터 확인 섹션
st.subheader("📊 입력된 데이터 정보")
st.dataframe(input_data)

# 5. 예측 실행 버튼
if st.button("예측하기"):
    try:
        # 스케일링 및 예측
        input_scaled = scaler.transform(input_data)
        predicted = lr_model.predict(input_scaled)
        prob = lr_model.predict_proba(input_scaled)

        # 결과 출력
        st.divider()
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("🔍 예측 결과")
            if predicted[0] == 1:
                st.error("**당뇨 위험군 (Positive)**으로 분류되었습니다.")
            else:
                st.success("**정상 (Negative)**으로 분류되었습니다.")

        with col2:
            st.subheader("📈 발병 확률")
            p_val = prob[0][1] * 100
            st.metric(label="당뇨 확률", value=f"{p_val:.1f}%")
            st.progress(p_val / 100)

    except NameError:
        st.warning("모델(`lr_model`)과 스케일러(`scaler`)가 정의되지 않았습니다. 실제 모델 파일(.pkl 등)을 로드하는 코드를 추가해 주세요.")
