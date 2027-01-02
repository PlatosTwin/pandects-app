import { ActionEmail } from '../components/action-email';

export interface VerifyEmailProps {
  VERIFY_URL: string;
  YEAR: string;
}

export const VerifyEmail = ({ VERIFY_URL, YEAR }: VerifyEmailProps) => (
  <ActionEmail
    previewText="Verify your email address"
    title="Verify your email"
    intro="Thanks for signing up. Verify your email to gain access to the API and unlock full search results."
    buttonLabel="Verify email"
    url={VERIFY_URL}
    year={YEAR}
  />
);

VerifyEmail.PreviewProps = {
  VERIFY_URL: 'https://pandects.org/verify-email?user_id=1&code=ABC123',
  YEAR: '2026',
} as VerifyEmailProps;

export default VerifyEmail;
