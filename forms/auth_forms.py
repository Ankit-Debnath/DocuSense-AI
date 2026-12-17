"""
Authentication Form Definitions
Provides secure Flask-WTF forms for registration and authentication workflows.
Enforces RFC-compliant email formatting, password length, and confirmation matching.
"""

import re
from flask_wtf import FlaskForm
from wtforms import StringField, PasswordField, SubmitField, BooleanField
from wtforms.validators import DataRequired, Length, EqualTo, ValidationError, Optional

# RFC 5322-compatible email syntax validation regex (avoids external email_validator dependency)
EMAIL_REGEX = re.compile(
    r"^[a-zA-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)+$"
)

# Minimum password length enforced across application registration
MIN_PASSWORD_LENGTH = 12
MAX_PASSWORD_LENGTH = 128


def validate_email_syntax(form, field):
    """
    Validates email format strictly on the server side:
    - Rejects empty, whitespace-only, or excessively long strings.
    - Requires valid user and domain structure with at least one dot in domain.
    - Rejects consecutive dots ('..') or invalid character placements.
    """
    val = (field.data or "").strip() if isinstance(field.data, str) else ""
    if not val:
        raise ValidationError("Email is required.")
    if len(val) > 254:
        raise ValidationError("Email address cannot exceed 254 characters.")
    if not EMAIL_REGEX.match(val) or ".." in val:
        raise ValidationError("Please provide a valid email address.")


class SignupForm(FlaskForm):
    """
    User registration form with name, email, password, and confirmation.
    Automatically normalizes email whitespace and casing.
    Enforces minimum 12-character passwords and matching confirmation.
    """
    name = StringField(
        "Full Name",
        validators=[
            Optional(),
            Length(max=100, message="Name cannot exceed 100 characters."),
        ],
        filters=[lambda x: x.strip() if isinstance(x, str) else x],
    )
    email = StringField(
        "Email",
        validators=[
            DataRequired(message="Email is required."),
            validate_email_syntax,
        ],
        filters=[lambda x: x.strip().lower() if isinstance(x, str) else x],
    )
    password = PasswordField(
        "Password",
        validators=[
            DataRequired(message="Password is required."),
            Length(
                min=MIN_PASSWORD_LENGTH,
                max=MAX_PASSWORD_LENGTH,
                message=f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."
            ),
        ],
    )
    confirm_password = PasswordField(
        "Confirm Password",
        validators=[
            DataRequired(message="Please confirm your password."),
            EqualTo("password", message="Passwords must match."),
        ],
    )
    submit = SubmitField("Create Account")


class LoginForm(FlaskForm):
    """
    User login form supporting email, password, and optional remember-me.
    Automatically normalizes email whitespace and casing.
    """
    email = StringField(
        "Email",
        validators=[
            DataRequired(message="Email is required."),
            validate_email_syntax,
        ],
        filters=[lambda x: x.strip().lower() if isinstance(x, str) else x],
    )
    password = PasswordField(
        "Password",
        validators=[
            DataRequired(message="Password is required."),
        ],
    )
    remember_me = BooleanField("Remember Me")
    submit = SubmitField("Sign In")


class ForgotPasswordForm(FlaskForm):
    """
    Form to request a password reset email link.
    Normalized email field with RFC-compliant validation.
    """
    email = StringField(
        "Email",
        validators=[
            DataRequired(message="Email is required."),
            validate_email_syntax,
        ],
        filters=[lambda x: x.strip().lower() if isinstance(x, str) else x],
    )
    submit = SubmitField("Send Recovery Link")


class ResetPasswordForm(FlaskForm):
    """
    Form to set a new password via a verified reset token.
    Enforces password length policy (min 12, max 128 characters) and matching confirmation.
    """
    password = PasswordField(
        "New Password",
        validators=[
            DataRequired(message="New password is required."),
            Length(
                min=MIN_PASSWORD_LENGTH,
                max=MAX_PASSWORD_LENGTH,
                message=f"Password must be between {MIN_PASSWORD_LENGTH} and {MAX_PASSWORD_LENGTH} characters long."
            ),
        ],
    )
    confirm_password = PasswordField(
        "Confirm New Password",
        validators=[
            DataRequired(message="Please confirm your new password."),
            EqualTo("password", message="Passwords must match."),
        ],
    )
    submit = SubmitField("Update Password")


class ChangePasswordForm(FlaskForm):
    """
    Form for authenticated users with existing passwords to change their password.
    Requires current password verification, enforces 12-128 character policy,
    and requires matching confirmation.
    """
    current_password = PasswordField(
        "Current Password",
        validators=[
            DataRequired(message="Current password is required."),
        ],
    )
    password = PasswordField(
        "New Password",
        validators=[
            DataRequired(message="New password is required."),
            Length(
                min=MIN_PASSWORD_LENGTH,
                max=MAX_PASSWORD_LENGTH,
                message=f"Password must be between {MIN_PASSWORD_LENGTH} and {MAX_PASSWORD_LENGTH} characters long."
            ),
        ],
    )
    confirm_password = PasswordField(
        "Confirm New Password",
        validators=[
            DataRequired(message="Please confirm your new password."),
            EqualTo("password", message="Passwords must match."),
        ],
    )
    submit = SubmitField("Change Password")


class SetInitialPasswordForm(FlaskForm):
    """
    Form for users without an existing password to set an initial password.
    Enforces 12-128 character policy and matching confirmation.
    """
    password = PasswordField(
        "New Password",
        validators=[
            DataRequired(message="New password is required."),
            Length(
                min=MIN_PASSWORD_LENGTH,
                max=MAX_PASSWORD_LENGTH,
                message=f"Password must be between {MIN_PASSWORD_LENGTH} and {MAX_PASSWORD_LENGTH} characters long."
            ),
        ],
    )
    confirm_password = PasswordField(
        "Confirm New Password",
        validators=[
            DataRequired(message="Please confirm your new password."),
            EqualTo("password", message="Passwords must match."),
        ],
    )
    submit = SubmitField("Set Password")


class ConfirmPasswordForm(FlaskForm):
    """
    Form for reauthenticating with password before sensitive account modifications.
    """
    password = PasswordField(
        "Password",
        validators=[
            DataRequired(message="Password is required to confirm this action."),
        ],
    )
    submit = SubmitField("Confirm")


class DeleteAccountForm(FlaskForm):
    """
    Form for authenticated users to permanently delete their account and associated data.
    Requires exact confirmation phrase ('DELETE MY ACCOUNT').
    Requires current password for password-authenticated users.
    """
    confirm_phrase = StringField(
        "Confirmation Phrase",
        validators=[
            DataRequired(message="Confirmation phrase is required."),
        ],
    )
    password = PasswordField("Current Password")
    submit = SubmitField("Permanently Delete Account")
