import { Button, Link, Section, Text } from '@react-email/components';
import {
  ActionFooter,
  button,
  buttonSection,
  copy,
} from '../components/action-email';
import { EmailLayout, accent } from '../components/layout';

export interface AccountExistsProps {
  LOGIN_URL: string;
  RESET_URL: string;
  YEAR: string;
}

export const AccountExists = ({ LOGIN_URL, RESET_URL, YEAR }: AccountExistsProps) => (
  <EmailLayout previewText="You already have an account">
    <Text style={copy}>This email address already has a Pandects account.</Text>

    <Section style={buttonSection}>
      <Button href={LOGIN_URL} style={button}>
        Sign in
      </Button>
      <Text style={resetLine}>
        <Link href={RESET_URL} style={resetLink}>
          Reset your password
        </Link>
      </Text>
    </Section>

    <ActionFooter year={YEAR} />
  </EmailLayout>
);

AccountExists.PreviewProps = {
  LOGIN_URL: 'https://pandects.org/login',
  RESET_URL: 'https://pandects.org/reset-password',
  YEAR: '2026',
} as AccountExistsProps;

export default AccountExists;

const resetLine = {
  fontSize: '14px',
  lineHeight: '22px',
  margin: '16px 0 0',
};

const resetLink = {
  color: accent,
  textDecoration: 'underline',
};
