import { Button, Heading, Hr, Link, Section, Text } from '@react-email/components';
import { EmailLayout, divider } from './layout';

// Same address as SUPPORT_CONTACT_EMAIL in backend/core/config.py.
const CONTACT_EMAIL = 'nmbogdan@alumni.stanford.edu';

// The verify-email and reset-password templates: one call-to-action button,
// the same URL as plain text, and the shared footer note.
export const ActionEmail = ({
  previewText,
  title,
  intro,
  buttonLabel,
  url,
  year,
}: {
  previewText: string;
  title: string;
  intro: string;
  buttonLabel: string;
  url: string;
  year: string;
}) => (
  <EmailLayout previewText={previewText}>
    <Heading style={titleStyle}>{title}</Heading>
    <Text style={copy}>{intro}</Text>

    <Section style={buttonSection}>
      <Button href={url} style={button}>
        {buttonLabel}
      </Button>
    </Section>

    <Text style={note}>
      If the button doesn&apos;t work, copy and paste this URL into your
      browser:
    </Text>
    <Section style={linkSection}>
      <Link href={url} style={link}>
        {url}
      </Link>
    </Section>

    <ActionFooter year={year} />
  </EmailLayout>
);

export const ActionFooter = ({ year }: { year: string }) => (
  <ContactFooter year={year} note="If you didn't request this email, you can safely ignore it. " />
);

export const ContactFooter = ({ year, note: lead = '' }: { year: string; note?: string }) => (
  <>
    <Hr style={divider} />

    <Text style={note}>
      {lead}Questions? Email{' '}
      <Link href={`mailto:${CONTACT_EMAIL}`} style={emailLink}>
        {CONTACT_EMAIL}
      </Link>
      .
    </Text>

    <Text style={footer}>© {year} Pandects</Text>
  </>
);

export const titleStyle = {
  color: '#0f172a',
  fontSize: '22px',
  fontWeight: 600,
  letterSpacing: '-0.01em',
  margin: '0 0 10px',
};

export const copy = {
  color: '#344964',
  fontSize: '14px',
  lineHeight: '22px',
  margin: '0',
};

export const buttonSection = {
  margin: '24px 0',
  textAlign: 'center' as const,
};

export const button = {
  backgroundColor: '#2563eb',
  color: '#ffffff',
  display: 'inline-block',
  fontSize: '14px',
  fontWeight: 600,
  padding: '12px 20px',
  textDecoration: 'none',
};

const note = {
  color: '#64748b',
  fontSize: '12px',
  lineHeight: '18px',
  margin: '0',
};

const linkSection = {
  backgroundColor: '#f8fafc',
  border: '1px solid #e2e8f0',
  marginTop: '10px',
  padding: '10px 12px',
};

const link = {
  color: '#0f172a',
  display: 'block',
  fontFamily: 'ui-monospace,SFMono-Regular,Menlo,Monaco,monospace',
  fontSize: '12px',
  lineHeight: '18px',
  textDecoration: 'none',
  wordBreak: 'break-all' as const,
};

const emailLink = {
  color: '#64748b',
  fontSize: '12px',
  lineHeight: '18px',
  textDecoration: 'underline',
};

const footer = {
  color: '#64748b',
  fontSize: '12px',
  lineHeight: '18px',
  margin: '16px 0 0',
};
