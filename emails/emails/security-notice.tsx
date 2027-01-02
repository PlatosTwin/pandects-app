import { Button, Heading, Section, Text } from '@react-email/components';
import { ContactFooter, button, buttonSection, copy, titleStyle } from '../components/action-email';
import { EmailLayout } from '../components/layout';

export interface SecurityNoticeProps {
  TITLE: string;
  MESSAGE: string;
  RESET_URL: string;
  YEAR: string;
}

export const SecurityNotice = ({ TITLE, MESSAGE, RESET_URL, YEAR }: SecurityNoticeProps) => (
  <EmailLayout previewText={TITLE}>
    <Heading style={titleStyle}>{TITLE}</Heading>
    <Text style={copy}>{MESSAGE}</Text>
    <Text style={nextParagraph}>
      If this was you, you can ignore this email. If not, reset your password,
      then delete any API keys you don&apos;t recognize in your account settings.
    </Text>

    <Section style={buttonSection}>
      <Button href={RESET_URL} style={button}>
        Reset password
      </Button>
    </Section>

    <ContactFooter year={YEAR} />
  </EmailLayout>
);

SecurityNotice.PreviewProps = {
  TITLE: 'Your password was changed',
  MESSAGE: 'The password of your Pandects account was just changed.',
  RESET_URL: 'https://pandects.org/reset-password',
  YEAR: '2026',
} as SecurityNoticeProps;

export default SecurityNotice;

const nextParagraph = { ...copy, margin: '12px 0 0' };
