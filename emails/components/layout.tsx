import type { ReactNode } from 'react';
import {
  Body,
  Container,
  Head,
  Html,
  Preview,
  Section,
  Text,
} from '@react-email/components';

// Shared by every template in emails/emails/. This folder sits outside
// emails/emails/ so the preview server does not list it as a template.
export const EmailLayout = ({
  previewText,
  children,
}: {
  previewText: string;
  children: ReactNode;
}) => (
  <Html>
    <Head>
      <title>{previewText}</title>
      {/* The colors are for a light background only. */}
      <meta name="color-scheme" content="light" />
      <meta name="supported-color-schemes" content="light" />
    </Head>
    <Preview>{previewText}</Preview>
    <Body style={main}>
      <Container style={container}>
        <Section style={brandSection}>
          <Text style={brandText}>Pandects</Text>
        </Section>

        {children}
      </Container>
    </Body>
  </Html>
);

// Buttons and links.
export const accent = '#2563eb';

export const divider = {
  borderColor: '#e2e8f0',
  margin: '24px 0',
};

const main = {
  backgroundColor: '#eef1f6',
  fontFamily:
    'ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI","Helvetica Neue",Arial,sans-serif',
  padding: '12px',
};

const container = {
  backgroundColor: '#ffffff',
  border: '1px solid #e2e8f0',
  margin: '44px auto',
  maxWidth: '520px',
  padding: '32px',
};

const brandSection = {
  marginBottom: '20px',
};

const brandText = {
  color: '#0f172a',
  fontSize: '14px',
  fontWeight: 600,
  margin: '0',
};
