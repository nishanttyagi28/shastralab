from __future__ import annotations

from pydantic import BaseModel


class FilingFigure(BaseModel):
    metric: str
    value: str
    unit: str
    currency: str | None = None


class FilingExcerpt(BaseModel):
    id: str
    ticker: str
    period: str
    source: str
    section: str
    url: str
    text: str
    figures: list[FilingFigure]


def _n(text: str) -> str:
    return " ".join(text.split())


_FILINGS: list[FilingExcerpt] = [
    FilingExcerpt(
        id="TCS.NS-Q1FY26",
        ticker="TCS.NS",
        period="Q1 FY2026 (quarter ended June 30, 2025)",
        source="Tata Consultancy Services press release filed with NSE, July 10, 2025",
        section="Press release, page 2, quarter highlights",
        url=(
            "https://nsearchives.nseindia.in/corporate/"
            "TCS_CORPCS_10072025160055_BM_Outcome_-_July_2025__pressrelease.pdf"
        ),
        text=_n(
            """
            MUMBAI, July 10, 2025: Tata Consultancy Services (BSE: 532540, NSE: TCS) reported its
            consolidated financial results according to Ind AS and IFRS, for the quarter ending
            June 30, 2025.
            Highlights of the Quarter Ended June 30, 2025
            • Revenue at ₹63,437 crore, +1.3% YoY, Decline of 3.1% YoY in Constant Currency
            • Operating Margin at 24.5%; an expansion of 30 bps QoQ
            • Net Income at ₹12,760 crore, +6.0% YoY | Net Margin at 20.1%
            • Net Cash from Operations at ₹12,804 crore i.e. 100.3% of Net Income
            • Workforce strength: 613,069 | Net Headcount addition of 6,071 YoY
            • LTM IT Services attrition rate at 13.8%
            • Dividend per share: ₹ 11 | Record date 16-Jul-2025 | Payment date 04-Aug-2025
            """
        ),
        figures=[
            FilingFigure(metric="revenue", value="63,437", unit="crore", currency="INR"),
            FilingFigure(metric="operating_margin", value="24.5%", unit="percent"),
            FilingFigure(metric="net_income", value="12,760", unit="crore", currency="INR"),
            FilingFigure(metric="net_margin", value="20.1%", unit="percent"),
            FilingFigure(
                metric="net_cash_from_operations", value="12,804", unit="crore", currency="INR"
            ),
            FilingFigure(metric="workforce", value="613,069", unit="employees"),
        ],
    ),
    FilingExcerpt(
        id="TCS.NS-Q4FY25",
        ticker="TCS.NS",
        period="Q4 FY2025 and FY2025 (year ended March 31, 2025)",
        source="Tata Consultancy Services press release filed with NSE, April 10, 2025",
        section="Press release, page 2, FY2025 and Q4 highlights",
        url=(
            "https://nsearchives.nseindia.in/corporate/"
            "TCS_CORPCS_10042025161039_BM_Outcome_-_April_2025__pressrelease_signed.pdf"
        ),
        text=_n(
            """
            TCS Crosses $30 Billion Revenue Milestone, Strong Order Book Reinforces Confidence in
            Long-Term Resilience
            - FY 25 Revenue ₹255,324 crore, Growth +6.0% YoY, + 4.2% in CC
            - Operating Margin at 24.3%; Net Margin at 19.0%
            - Strong TCV performance at $39.4 billion for FY25 and at $12.2 billion for Q4
            MUMBAI, April 10, 2025: Tata Consultancy Services (BSE: 532540, NSE: TCS) reported its
            consolidated financial results according to Ind AS and IFRS, for the quarter and full
            year ending March 31, 2025.
            Q4 FY 2025: Quarterly Highlights
            • Revenue at ₹64,479 crore, +5.3% YoY (CC: 2.5%)
            • Operating Margin: 24.2%
            • Net Margin: 19.0%
            """
        ),
        figures=[
            FilingFigure(metric="fy_revenue", value="255,324", unit="crore", currency="INR"),
            FilingFigure(metric="fy_operating_margin", value="24.3%", unit="percent"),
            FilingFigure(metric="fy_net_margin", value="19.0%", unit="percent"),
            FilingFigure(metric="fy_tcv", value="39.4", unit="billion", currency="USD"),
            FilingFigure(metric="q4_tcv", value="12.2", unit="billion", currency="USD"),
            FilingFigure(metric="q4_revenue", value="64,479", unit="crore", currency="INR"),
            FilingFigure(metric="q4_operating_margin", value="24.2%", unit="percent"),
        ],
    ),
    FilingExcerpt(
        id="INFY.NS-Q1FY26",
        ticker="INFY.NS",
        period="Q1 FY2026 (quarter ended June 30, 2025)",
        source="Infosys press release filed with NSE, July 23, 2025",
        section="Press release, pages 1-2 and page 8 IFRS statement extract",
        url=(
            "https://nsearchives.nseindia.in/corporate/"
            "Infosys_23072025153626_Outcome23072025.pdf"
        ),
        text=_n(
            """
            Bengaluru, India – July 23, 2025: Infosys (NSE, BSE, NYSE: INFY), a global leader in
            next-generation digital services and consulting, delivered $4,941 million in Q1
            revenues, year on year growth of 3.8% and sequential growth of 2.6% in constant
            currency. Operating margin was at 20.8%. Free cash flow generation was strong at $884
            million, 109.3% of net profit. TCV of large deal wins was $3.8 billion, with 55% net
            new. ROE improved by 140 bps to 30.4%.
            For the quarter ended June 30, 2025
            • Revenues in CC terms grew by 3.8% YoY and by 2.6% QoQ
            • Reported revenues at ₹42,279 crores, growth of 7.5% YoY
            • Operating margin at 20.8%, decline of 0.3% YoY and decline of 0.2% QoQ
            • Basic EPS at ₹16.70, increase of 8.6% YoY
            Extracted from the Condensed Consolidated statement of Comprehensive Income under IFRS
            for: (in ₹ crore except per equity share data)
            3 months ended June 30, 2025
            Revenues 42,279 39,315
            Operating profit 8,803 8,288
            Net profit (after non-controlling interest) 6,921 6,368
            Basic EPS (₹) 16.70 15.38
            """
        ),
        figures=[
            FilingFigure(metric="revenue_usd", value="4,941", unit="million", currency="USD"),
            FilingFigure(metric="revenue_inr", value="42,279", unit="crore", currency="INR"),
            FilingFigure(metric="operating_margin", value="20.8%", unit="percent"),
            FilingFigure(metric="basic_eps", value="16.70", unit="per share", currency="INR"),
            FilingFigure(metric="net_profit", value="6,921", unit="crore", currency="INR"),
        ],
    ),
    FilingExcerpt(
        id="INFY.NS-Q2FY26",
        ticker="INFY.NS",
        period="Q2 FY2026 (quarter ended September 30, 2025)",
        source="Infosys press release filed with NSE, October 16, 2025",
        section="Press release, pages 1-2 and page 8 IFRS statement extract",
        url=(
            "https://nsearchives.nseindia.in/corporate/"
            "Infosys_16102025160458_BM_Outcome_Oct162025.pdf"
        ),
        text=_n(
            """
            Bengaluru, India – October 16, 2025: Infosys (NSE, BSE, NYSE: INFY), a global leader in
            next-generation digital services and consulting, delivered $5,076 million in Q2
            revenues, year on year growth of 2.9% and sequential growth of 2.2% in constant
            currency. Operating margin was at 21.0%. Free cash flow generation was strong at $1.1
            billion, 131.1% of net profit. TCV of large deal wins was $3.1 billion, with net new of
            67%. Employee headcount increased by 8,203.
            For the quarter ended September 30, 2025
            • Reported revenues at $5,076 million, growth of 3.7% YoY
            • Operating margin at 21.0%, decline of 0.1% YoY and growth of 0.2% QoQ
            • Basic EPS at $0.20, growth of 7.9% YoY
            Extracted from the Condensed Consolidated statement of Comprehensive Income under IFRS
            for: (in ₹ crore except per equity share data)
            3 months ended September 30, 2025
            Revenues 44,490 40,986 86,769 80,300
            Operating profit 9,353 8,649 18,157 16,937
            Net profit (after non-controlling interest) 7,364 6,506 14,285 12,874
            Basic EPS (₹) 17.76 15.71 34.47 31.09
            """
        ),
        figures=[
            FilingFigure(metric="revenue_usd", value="5,076", unit="million", currency="USD"),
            FilingFigure(metric="revenue_inr", value="44,490", unit="crore", currency="INR"),
            FilingFigure(metric="operating_margin", value="21.0%", unit="percent"),
            FilingFigure(metric="basic_eps", value="17.76", unit="per share", currency="INR"),
            FilingFigure(metric="net_profit", value="7,364", unit="crore", currency="INR"),
        ],
    ),
    FilingExcerpt(
        id="RELIANCE.NS-Q1FY26",
        ticker="RELIANCE.NS",
        period="Q1 FY2026 (quarter ended June 30, 2025)",
        source="Reliance Industries media release filed with NSE, July 18, 2025",
        section="Media release, page 2, consolidated financial highlights",
        url=(
            "https://nsearchives.nseindia.in/corporate/"
            "kavinavora_18072025193938_SE_MR.pdf"
        ),
        text=_n(
            """
            18th July, 2025
            CONSOLIDATED RESULTS FOR QUARTER ENDED 30TH JUNE, 2025
            Highest-Ever Consolidated Quarterly EBITDA And Net Profit
            CONSOLIDATED FINANCIAL HIGHLIGHTS (₹ in crore)
            1 Gross Revenue 273,252 288,138 257,823 6.0 1,071,174
            2 EBITDA 58,024 48,737 42,748 35.7 183,422
            3 EBITDA margin (%) 21.2 16.9 16.6 460 bps 17.1
            6 Profit Before Tax 37,146 29,103 23,234 59.9 106,017
            8 Profit After Tax 30,681 22,434 17,448 75.8 80,787
            10 Profit After Tax and Share of Profit/(Loss) of Associates & JVs 30,783 22,611 17,445
            76.5 81,309
            """
        ),
        figures=[
            FilingFigure(metric="gross_revenue", value="273,252", unit="crore", currency="INR"),
            FilingFigure(metric="ebitda", value="58,024", unit="crore", currency="INR"),
            FilingFigure(metric="profit_before_tax", value="37,146", unit="crore", currency="INR"),
            FilingFigure(metric="profit_after_tax", value="30,681", unit="crore", currency="INR"),
            FilingFigure(
                metric="pat_including_associates", value="30,783", unit="crore", currency="INR"
            ),
        ],
    ),
    FilingExcerpt(
        id="RELIANCE.NS-Q2FY26",
        ticker="RELIANCE.NS",
        period="Q2 FY2026 (quarter ended September 30, 2025)",
        source="Reliance Industries media release filed with NSE, October 17, 2025",
        section="Media release, page 2, consolidated financial highlights",
        url=(
            "https://nsearchives.nseindia.in/corporate/"
            "kavinavora_17102025190605_SE_MR.pdf"
        ),
        text=_n(
            """
            17th October, 2025
            CONSOLIDATED RESULTS FOR QUARTER ENDED 30TH SEPTEMBER, 2025
            Consolidated EBITDA up 14.6% Y-o-Y, Net Profit up 14.3% Y-o-Y
            CONSOLIDATED FINANCIAL HIGHLIGHTS (₹ in crore)
            1 Gross Revenue 283,548 273,252 258,027 9.9 556,800 515,850 1,071,174
            2 EBITDA 50,367 58,024 43,934 14.6 108,391 86,682 183,422
            3 EBITDA margin (%) 17.8 21.2 17.0 80 bps 19.5 16.8 17.1
            6 Profit Before Tax 29,124 37,146 25,037 16.3 66,270 48,271 106,017
            8 Profit After Tax 22,146 30,681 19,101 15.9 52,827 36,549 80,787
            10 Profit After Tax and Share of Profit/(Loss) of Associates & JVs 22,092 30,783 19,323
            14.3
            """
        ),
        figures=[
            FilingFigure(metric="gross_revenue", value="283,548", unit="crore", currency="INR"),
            FilingFigure(metric="ebitda", value="50,367", unit="crore", currency="INR"),
            FilingFigure(metric="profit_before_tax", value="29,124", unit="crore", currency="INR"),
            FilingFigure(metric="profit_after_tax", value="22,146", unit="crore", currency="INR"),
            FilingFigure(
                metric="pat_including_associates", value="22,092", unit="crore", currency="INR"
            ),
        ],
    ),
    FilingExcerpt(
        id="HDFCBANK.NS-Q1FY26",
        ticker="HDFCBANK.NS",
        period="Q1 FY2026 (quarter ended June 30, 2025)",
        source="HDFC Bank news release filed with NSE, July 19, 2025",
        section="News release, pages 1-2, standalone financial results",
        url=(
            "https://nsearchives.nseindia.in/corporate/"
            "HDFCBANK_19072025144748_SEintimationBMFinancial_Results19jul2025_FINAL.pdf"
        ),
        text=_n(
            """
            FINANCIAL RESULTS (INDIAN GAAP) FOR THE QUARTER ENDED JUNE 30, 2025
            The Board of Directors of HDFC Bank Limited approved the Bank's (Indian GAAP) results
            for the quarter ended June 30, 2025, at its meeting held in Mumbai on Saturday, July
            19, 2025.
            STANDALONE FINANCIAL RESULTS:
            Profit & Loss Account: Quarter ended June 30, 2025
            The Bank's net revenue was ₹531.7 billion (including transaction gains of ₹91.3 billion
            from a partial divestment through an offer for sale in the recent IPO of its subsidiary
            HDB Financial Services Ltd.) for the quarter ended June 30, 2025 as against ₹405.1
            billion for the quarter ended June 30, 2024.
            Net interest income (interest earned less interest expended) for the quarter ended June
            30, 2025 grew by 5.4% to ₹314.4 billion from ₹298.4 billion for the quarter ended June
            30, 2024.
            Profit before tax (PBT) for the quarter ended June 30, 2025 was at ₹212.9 billion.
            Profit after tax (PAT) for the quarter was at ₹181.6 billion, a growth of 12.2% over the
            quarter ended June 30, 2024.
            """
        ),
        figures=[
            FilingFigure(metric="net_revenue", value="531.7", unit="billion", currency="INR"),
            FilingFigure(
                metric="net_interest_income", value="314.4", unit="billion", currency="INR"
            ),
            FilingFigure(metric="profit_before_tax", value="212.9", unit="billion", currency="INR"),
            FilingFigure(metric="profit_after_tax", value="181.6", unit="billion", currency="INR"),
        ],
    ),
    FilingExcerpt(
        id="HDFCBANK.NS-Q3FY26",
        ticker="HDFCBANK.NS",
        period="Q3 FY2026 (quarter ended December 31, 2025)",
        source="HDFC Bank news release filed with NSE, January 17, 2026",
        section="News release, pages 1-3, standalone financial results",
        url=(
            "https://nsearchives.nseindia.in/corporate/"
            "HDFCBANK_17012026150829_SEResultReg3017012026.pdf"
        ),
        text=_n(
            """
            FINANCIAL RESULTS (INDIAN GAAP) FOR THE QUARTER AND NINE MONTHS ENDED DECEMBER 31, 2025
            The Board of Directors of HDFC Bank Limited approved the Bank's (Indian GAAP) results
            for the quarter and nine months ended December 31, 2025, at its meeting held in Mumbai
            on Saturday, January 17, 2026.
            STANDALONE FINANCIAL RESULTS:
            Profit & Loss Account: Quarter ended December 31, 2025
            The Bank's net revenue grew by 8.9% to ₹458.7 billion for the quarter ended December
            31, 2025 from ₹421.1 billion for the quarter ended December 31, 2024.
            Net interest income (interest earned less interest expended) for the quarter ended
            December 31, 2025 grew by 6.4% to ₹326.2 billion from ₹306.5 billion for the quarter
            ended December 31, 2024. Core net interest margin was at 3.35% on total assets, and
            3.51% based on interest earning assets.
            Profit before tax (PBT) for the quarter ended December 31, 2025 was at ₹242.6 billion.
            Profit after tax (PAT) for the quarter was at ₹186.5 billion, a growth of 11.5% over
            the quarter ended December 31, 2024.
            """
        ),
        figures=[
            FilingFigure(metric="net_revenue", value="458.7", unit="billion", currency="INR"),
            FilingFigure(
                metric="net_interest_income", value="326.2", unit="billion", currency="INR"
            ),
            FilingFigure(
                metric="core_net_interest_margin", value="3.35%", unit="percent"
            ),
            FilingFigure(metric="profit_before_tax", value="242.6", unit="billion", currency="INR"),
            FilingFigure(metric="profit_after_tax", value="186.5", unit="billion", currency="INR"),
        ],
    ),
    FilingExcerpt(
        id="AAPL-Q3FY25",
        ticker="AAPL",
        period="Q3 FY2025 (quarter ended June 28, 2025)",
        source="Apple Inc. Form 8-K Exhibit 99.1, July 31, 2025",
        section="Exhibit 99.1, press release and condensed consolidated statements of operations",
        url=(
            "https://www.sec.gov/Archives/edgar/data/320193/"
            "000032019325000071/a8-kex991q3202506282025.htm"
        ),
        text=_n(
            """
            CUPERTINO, CALIFORNIA — Apple today announced financial results for its fiscal 2025
            third quarter ended June 28, 2025. The Company posted quarterly revenue of $94.0
            billion, up 10 percent year over year, and quarterly diluted earnings per share of
            $1.57, up 12 percent year over year.
            CONDENSED CONSOLIDATED STATEMENTS OF OPERATIONS (Unaudited) (In millions, except
            number of shares which are reflected in thousands and per share amounts)
            Three Months Ended June 28, 2025 June 28, 2024
            Net income $ 23,434 $ 21,448
            Earnings per share: Diluted $ 1.57 $ 1.40
            """
        ),
        figures=[
            FilingFigure(metric="revenue", value="94.0", unit="billion", currency="USD"),
            FilingFigure(metric="diluted_eps", value="1.57", unit="per share", currency="USD"),
            FilingFigure(metric="net_income", value="23,434", unit="million", currency="USD"),
        ],
    ),
    FilingExcerpt(
        id="AAPL-Q4FY25",
        ticker="AAPL",
        period="Q4 FY2025 (quarter ended September 27, 2025)",
        source="Apple Inc. Form 8-K Exhibit 99.1, October 30, 2025",
        section="Exhibit 99.1, press release and condensed consolidated statements of operations",
        url=(
            "https://www.sec.gov/Archives/edgar/data/320193/"
            "000032019325000077/a8-kex991q4202509272025.htm"
        ),
        text=_n(
            """
            CUPERTINO, CALIFORNIA — Apple today announced financial results for its fiscal 2025
            fourth quarter ended September 27, 2025. The Company posted quarterly revenue of
            $102.5 billion, up 8 percent year over year. Diluted earnings per share was $1.85, up
            13 percent year over year on an adjusted basis.
            Our September quarter results capped off a record fiscal year, with revenue reaching
            $416 billion, as well as double-digit EPS growth.
            CONDENSED CONSOLIDATED STATEMENTS OF OPERATIONS (Unaudited) (In millions, except
            number of shares which are reflected in thousands and per share amounts)
            Three Months Ended September 27, 2025 September 28, 2024
            Net income $ 27,466 $ 14,736
            Earnings per share: Diluted $ 1.85 $ 0.97
            """
        ),
        figures=[
            FilingFigure(metric="revenue", value="102.5", unit="billion", currency="USD"),
            FilingFigure(metric="diluted_eps", value="1.85", unit="per share", currency="USD"),
            FilingFigure(metric="net_income", value="27,466", unit="million", currency="USD"),
            FilingFigure(metric="fy_revenue", value="416", unit="billion", currency="USD"),
        ],
    ),
    FilingExcerpt(
        id="MSFT-Q1FY26",
        ticker="MSFT",
        period="Q1 FY2026 (quarter ended September 30, 2025)",
        source="Microsoft Corp. Form 8-K Exhibit 99.1, October 29, 2025",
        section="Exhibit 99.1, press release results summary",
        url=(
            "https://www.sec.gov/Archives/edgar/data/789019/"
            "000119312525256310/msft-ex99_1.htm"
        ),
        text=_n(
            """
            REDMOND, Wash. — October 29, 2025 — Microsoft Corp. today announced the following
            results for the quarter ended September 30, 2025, as compared to the corresponding
            period of last fiscal year:
            • Revenue was $77.7 billion and increased 18% (up 17% in constant currency)
            • Operating income was $38.0 billion and increased 24% (up 22% in constant currency)
            • Net income, on a GAAP basis, was $27.7 billion and increased 12%, and on a non-GAAP
            basis was $30.8 billion and increased 22% (up 21% in constant currency)
            • Diluted earnings per share, on a GAAP basis, was $3.72 and increased 13%, and on a
            non-GAAP basis was $4.13 and increased 23% (up 21% in constant currency)
            """
        ),
        figures=[
            FilingFigure(metric="revenue", value="77.7", unit="billion", currency="USD"),
            FilingFigure(metric="operating_income", value="38.0", unit="billion", currency="USD"),
            FilingFigure(
                metric="net_income_gaap", value="27.7", unit="billion", currency="USD"
            ),
            FilingFigure(
                metric="diluted_eps_gaap", value="3.72", unit="per share", currency="USD"
            ),
        ],
    ),
    FilingExcerpt(
        id="MSFT-Q4FY25",
        ticker="MSFT",
        period="Q4 FY2025 (quarter ended June 30, 2025)",
        source="Microsoft Corp. Form 8-K Exhibit 99.1, July 30, 2025",
        section="Exhibit 99.1, press release results summary",
        url=(
            "https://www.sec.gov/Archives/edgar/data/789019/"
            "000095017025100226/msft-ex99_1.htm"
        ),
        text=_n(
            """
            REDMOND, Wash. — July 30, 2025 — Microsoft Corp. today announced the following results
            for the quarter ended June 30, 2025, as compared to the corresponding period of last
            fiscal year:
            • Revenue was $76.4 billion and increased 18% (up 17% in constant currency)
            • Operating income was $34.3 billion and increased 23% (up 22% in constant currency)
            • Net income was $27.2 billion and increased 24% (up 22% in constant currency)
            • Diluted earnings per share was $3.65 and increased 24% (up 22% in constant currency)
            Microsoft Cloud revenue reaching $46.7 billion, up 27% (up 25% in constant currency)
            year-over-year, and Azure surpassed $75 billion in revenue, up 34 percent.
            """
        ),
        figures=[
            FilingFigure(metric="revenue", value="76.4", unit="billion", currency="USD"),
            FilingFigure(metric="operating_income", value="34.3", unit="billion", currency="USD"),
            FilingFigure(metric="net_income", value="27.2", unit="billion", currency="USD"),
            FilingFigure(metric="diluted_eps", value="3.65", unit="per share", currency="USD"),
            FilingFigure(
                metric="microsoft_cloud_revenue", value="46.7", unit="billion", currency="USD"
            ),
        ],
    ),
]


def load_filings() -> list[FilingExcerpt]:
    return list(_FILINGS)
