import type { SidebarsConfig } from "@docusaurus/plugin-content-docs";

const sidebar: SidebarsConfig = {
  apisidebar: [
    {
      type: "doc",
      id: "pandects/pandects-api",
    },
    {
      type: "category",
      label: "agreements",
      link: {
        type: "doc",
        id: "pandects/agreements",
      },
      items: [
        {
          type: "doc",
          id: "pandects/list-agreements",
          label: "/v1/agreements",
          className: "api-method get",
        },
        {
          type: "doc",
          id: "pandects/get-agreement",
          label: "/v1/agreements/{agreement_uuid}",
          className: "api-method get",
        },
        {
          type: "doc",
          id: "pandects/list-agreement-sections",
          label: "/v1/agreements/{agreement_uuid}/sections",
          className: "api-method get",
        },
        {
          type: "doc",
          id: "pandects/get-agreement-reader-index",
          label: "/v1/agreements/{agreement_uuid}/reader-index",
          className: "api-method get",
        },
        {
          type: "doc",
          id: "pandects/get-agreement-tax-clauses",
          label: "/v1/agreements/{agreement_uuid}/tax-clauses",
          className: "api-method get",
        },
      ],
    },
    {
      type: "category",
      label: "sections",
      link: {
        type: "doc",
        id: "pandects/sections",
      },
      items: [
        {
          type: "doc",
          id: "pandects/list-sections",
          label: "/v1/sections",
          className: "api-method get",
        },
        {
          type: "doc",
          id: "pandects/get-section",
          label: "/v1/sections/{section_uuid}",
          className: "api-method get",
        },
        {
          type: "doc",
          id: "pandects/get-section-tax-clauses",
          label: "/v1/sections/{section_uuid}/tax-clauses",
          className: "api-method get",
        },
      ],
    },
    {
      type: "category",
      label: "tax-clauses",
      link: {
        type: "doc",
        id: "pandects/tax-clauses",
      },
      items: [
        {
          type: "doc",
          id: "pandects/list-tax-clauses",
          label: "/v1/tax-clauses",
          className: "api-method get",
        },
      ],
    },
    {
      type: "category",
      label: "agreements_search",
      link: {
        type: "doc",
        id: "pandects/search-agreements",
      },
      items: [
        {
          type: "doc",
          id: "pandects/search-agreements",
          label: "/v1/search/agreements",
          className: "api-method get",
        },
      ],
    },
    {
      type: "category",
      label: "taxonomy",
      link: {
        type: "doc",
        id: "pandects/taxonomy",
      },
      items: [
        {
          type: "doc",
          id: "pandects/get-taxonomy",
          label: "/v1/taxonomy",
          className: "api-method get",
        },
        {
          type: "doc",
          id: "pandects/get-taxonomy-counts",
          label: "/v1/taxonomy/counts",
          className: "api-method get",
        },
      ],
    },
    {
      type: "category",
      label: "tax-clause-taxonomy",
      link: {
        type: "doc",
        id: "pandects/tax-clause-taxonomy",
      },
      items: [
        {
          type: "doc",
          id: "pandects/get-tax-clause-taxonomy",
          label: "/v1/taxonomy/tax-clauses",
          className: "api-method get",
        },
        {
          type: "doc",
          id: "pandects/get-tax-clause-taxonomy-counts",
          label: "/v1/taxonomy/tax-clauses/counts",
          className: "api-method get",
        },
      ],
    },
    {
      type: "category",
      label: "naics",
      link: {
        type: "doc",
        id: "pandects/naics",
      },
      items: [
        {
          type: "doc",
          id: "pandects/get-naics",
          label: "/v1/naics",
          className: "api-method get",
        },
      ],
    },
    {
      type: "category",
      label: "counsel",
      link: {
        type: "doc",
        id: "pandects/counsel",
      },
      items: [
        {
          type: "doc",
          id: "pandects/get-counsel",
          label: "/v1/counsel",
          className: "api-method get",
        },
      ],
    },
    {
      type: "category",
      label: "dumps",
      link: {
        type: "doc",
        id: "pandects/dumps",
      },
      items: [
        {
          type: "doc",
          id: "pandects/list-dumps",
          label: "/v1/dumps",
          className: "api-method get",
        },
      ],
    },
    {
      type: "category",
      label: "changelog",
      link: {
        type: "doc",
        id: "pandects/changelog",
      },
      items: [
        {
          type: "doc",
          id: "pandects/get-changelog",
          label: "/v1/changelog",
          className: "api-method get",
        },
      ],
    },
  ],
};

export default sidebar.apisidebar;
