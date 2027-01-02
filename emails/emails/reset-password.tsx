import { ActionEmail } from '../components/action-email';

export interface ResetPasswordProps {
  RESET_URL: string;
  YEAR: string;
}

export const ResetPassword = ({ RESET_URL, YEAR }: ResetPasswordProps) => (
  <ActionEmail
    previewText="Reset your password"
    title="Reset your password"
    intro="We received a request to reset your password. Use the button below to choose a new one."
    buttonLabel="Reset password"
    url={RESET_URL}
    year={YEAR}
  />
);

ResetPassword.PreviewProps = {
  RESET_URL: '{{{RESET_URL}}}',
  YEAR: '{{{YEAR}}}',
} as ResetPasswordProps;

export default ResetPassword;
