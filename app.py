import streamlit as st
from supabase import create_client

# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Cloud Image Processing Service",
    page_icon="🖼️",
    layout="wide"
)

# --------------------------------------------------
# 2. Supabase connection
# --------------------------------------------------

def get_supabase_client():
    return create_client(
        st.secrets["SUPABASE_URL"],
        st.secrets["SUPABASE_ANON_KEY"]
    )


# --------------------------------------------------
# 3. Session state initialization
# --------------------------------------------------

if "supabase" not in st.session_state:
    st.session_state.supabase = get_supabase_client()

if "user" not in st.session_state:
    st.session_state.user = None

if "auth_page" not in st.session_state:
    st.session_state.auth_page = "Login"

if "auth_message" not in st.session_state:
    st.session_state.auth_message = None


supabase = st.session_state.supabase


# --------------------------------------------------
# 4. Authentication messages
# --------------------------------------------------

def show_message():
    message = st.session_state.get("auth_message")

    if message:
        message_type, message_text = message

        if message_type == "success":
            st.success(message_text)
        elif message_type == "error":
            st.error(message_text)
        else:
            st.info(message_text)


# --------------------------------------------------
# 5. Login
# --------------------------------------------------



def login_page():

    st.subheader("Login to Your Account")

    with st.form("login_form"):

        email = st.text_input("Email Address")

        password = st.text_input(
            "Password",
            type="password"
        )

        submitted = st.form_submit_button(
            "Login",
            use_container_width=True
        )

        if submitted:

            try:
                response = supabase.auth.sign_in_with_password({
                    "email": email.strip(),
                    "password": password
                })

                st.session_state.user = response.user
                st.session_state.auth_message = None
                st.rerun()

            except Exception as e:
                st.error("NEW LOGIN CODE IS RUNNING")
                st.write("Error type:", type(e).__name__)
                st.write("Error details:", str(e))

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Create Account"):
            st.session_state.auth_page = "Register"
            st.rerun()

    with col2:
        if st.button("Forgot Password?"):
            st.session_state.auth_page = "Forgot Password"
            st.rerun()

# --------------------------------------------------
# 6. Registration
# --------------------------------------------------

def register_page():

    st.subheader("Create a New Account")

    with st.form("register_form"):

        email = st.text_input("Email Address")

        password = st.text_input(
            "Password",
            type="password"
        )

        confirm_password = st.text_input(
            "Confirm Password",
            type="password"
        )

        submitted = st.form_submit_button(
            "Register",
            use_container_width=True
        )

        if submitted:

            if not email.strip():
                st.error("Please enter your email address.")

            elif len(password) < 8:
                st.error("Password must contain at least 8 characters.")

            elif password != confirm_password:
                st.error("Passwords do not match.")

            else:

                try:
                    response = supabase.auth.sign_up({
                        "email": email.strip(),
                        "password": password
                    })

                    st.success(
                        "Registration successful. "
                        "Please check your email to confirm your account."
                    )

                except Exception as e:
                    st.error(f"Registration failed: {e}")

    if st.button("Back to Login"):
        st.session_state.auth_page = "Login"
        st.rerun()


# --------------------------------------------------
# 7. Password recovery
# --------------------------------------------------

def forgot_password_page():

    st.subheader("Reset Your Password")

    email = st.text_input("Registered Email Address")

    if st.button("Send Password Reset Email"):

        if not email.strip():
            st.error("Please enter your email address.")

        else:

            try:
                supabase.auth.reset_password_for_email(
                    email.strip(),
                    options={
                        "redirect_to": st.secrets["APP_URL"]
                    }
                )

                st.success(
                    "If the account is eligible, "
                    "a password reset email will be sent."
                )

           except Exception as e:
                    st.error("Password reset failed.")
                    st.write("Error type:", type(e).__name__)
                    st.write("Error details:", str(e))

    if st.button("Back to Login"):
        st.session_state.auth_page = "Login"
        st.rerun()
#----------------

# --------------------------------------------------
# 7.1. Password update after recovery
# --------------------------------------------------

def update_password_page():

    st.subheader("Create a New Password")

    with st.form("update_password_form"):

        new_password = st.text_input(
            "New Password",
            type="password"
        )

        confirm_password = st.text_input(
            "Confirm New Password",
            type="password"
        )

        submitted = st.form_submit_button(
            "Update Password",
            use_container_width=True
        )

        if submitted:

            if len(new_password) < 8:
                st.error("Password must contain at least 8 characters.")

            elif new_password != confirm_password:
                st.error("Passwords do not match.")

            else:

                try:
                    response = supabase.auth.update_user({
                        "password": new_password
                    })

                    st.session_state.user = response.user
                    st.session_state.auth_page = "Login"
                    st.success("Password updated successfully.")

                except Exception:
                    st.error(
                        "Unable to update password. "
                        "Please request a new reset link."
                    )


# --------------------------------------------------
# 7.2. Email confirmation and password recovery callback
# --------------------------------------------------

def handle_auth_callback():

    token_hash = st.query_params.get("token_hash")
    auth_type = st.query_params.get("type")

    if not token_hash or not auth_type:
        return

    if auth_type not in ("email", "recovery"):
        return

    try:

        response = supabase.auth.verify_otp({
            "token_hash": token_hash,
            "type": auth_type
        })

        if auth_type == "email":

            st.session_state.user = response.user
            st.session_state.auth_message = (
                "success",
                "Email confirmed successfully. You can now access your account."
            )
            st.session_state.auth_page = "Login"

        elif auth_type == "recovery":

            st.session_state.user = response.user
            st.session_state.auth_page = "Update Password"

        st.query_params.clear()

    except Exception:

        st.session_state.auth_message = (
            "error",
            "The confirmation or recovery link is invalid or has expired."
        )

        st.query_params.clear()

#----------------

# --------------------------------------------------
# 8. Protected application
# --------------------------------------------------

def main_application():

    st.title("Cloud Image Processing as a Service")

    st.success(
        f"Welcome, {st.session_state.user.email}"
    )

    st.write(
        "You are successfully authenticated."
    )

    if st.button("Logout"):

        try:
            supabase.auth.sign_out()
        finally:
            st.session_state.user = None
            st.session_state.auth_page = "Login"
            st.rerun()



# --------------------------------------------------
# 9. Main application controller
# --------------------------------------------------

handle_auth_callback()

st.title("TEST VERSION 2026")

if st.session_state.user is not None:

    if st.session_state.auth_page == "Update Password":
        update_password_page()

    else:
        main_application()

else:

    show_message()

    if st.session_state.auth_page == "Login":
        login_page()

    elif st.session_state.auth_page == "Register":
        register_page()

    elif st.session_state.auth_page == "Forgot Password":
        forgot_password_page()

    elif st.session_state.auth_page == "Update Password":
        update_password_page()
