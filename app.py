import streamlit as st
import pandas as pd
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from typing import Optional, List

# 1. Page Configuration
st.set_page_config(page_title="Invoice Automation - Universal No-Template Suite", layout="wide")
st.title("📄 Enterprise Universal Invoice Extraction & Reconciliation Suite")
st.write("Upload a batch of invoices from any vendor layout. The AI dynamically extracts and reconciles taxes, line items, and totals.")

# 2. Priority 1: Flexible, Universal Schema for Any Vendor Layout
class LineItem(BaseModel):
    description: str = Field(..., description="Description of the item or service")
    hsn_sac: Optional[str] = Field(None, description="HSN or SAC code if available")
    quantity: Optional[float] = Field(None, description="Quantity ordered/delivered")
    unit_price: Optional[float] = Field(None, description="Price per unit")
    amount: float = Field(..., description="Total line amount")

class InvoiceSchema(BaseModel):
    vendor_name: str = Field(..., description="Name of the supplier/vendor issuing the invoice")
    invoice_number: str = Field(..., description="Invoice identifier or bill number")
    invoice_date: Optional[str] = Field(None, description="Date the invoice was issued")
    due_date: Optional[str] = Field(None, description="Payment due date or terms")
    vendor_gstin: Optional[str] = Field(None, description="15-character GSTIN of the vendor/supplier")
    buyer_gstin: Optional[str] = Field(None, description="15-character GSTIN of the recipient/buyer")
    
    # Dynamic line items breakdown
    line_items: List[LineItem] = Field([], description="List of all purchased items or services")
    
    # Financial fields
    taxable_amount: Optional[float] = Field(None, description="Subtotal amount before taxes / assessable value")
    tax_percentage: Optional[float] = Field(None, description="Tax percentage rate if shown as a combined rate (e.g., 18 for 18%)")
    tax_amount: Optional[float] = Field(None, description="Unified or general tax amount extracted from invoice")
    cgst_amount: Optional[float] = Field(None, description="Central GST amount if itemized separately")
    sgst_amount: Optional[float] = Field(None, description="State GST amount if itemized separately")
    igst_amount: Optional[float] = Field(None, description="Integrated GST amount if itemized separately")
    additional_charges: Optional[float] = Field(0.0, description="Shipping, packaging, or other extra fees if any")
    total_amount: float = Field(..., description="Grand total including all taxes (TOTAL DUE / Bill Total)")
    
    # Literal text tracking
    raw_tax_label: Optional[str] = Field(None, description="The exact text label printed next to the tax line, e.g., 'Tax (18%)'")
    currency: Optional[str] = Field("INR", description="Currency code, e.g., INR, USD")

# 3. Sidebar Configuration & Demo Mode
st.sidebar.header("Configuration")
api_key = st.sidebar.text_input("Enter your Gemini API Key", type="password")
st.sidebar.markdown("[Get an API key here](https://aistudio.google.com/)")

st.sidebar.markdown("---")
st.sidebar.subheader("🧪 Presentation Mode")
enable_demo_mode = st.sidebar.checkbox("Enable Demo / Sample Data (No API Key Required)")

if "extracted_records" not in st.session_state:
    st.session_state["extracted_records"] = []

# Demo Mode Data (Including the BluePeak sample layout)
if enable_demo_mode and not st.session_state["extracted_records"]:
    st.session_state["extracted_records"] = [
        {
            "vendor_name": "BluePeak Office Supplies",
            "invoice_number": "INV-2026-0001",
            "invoice_date": "13 Jan 2026",
            "due_date": "Due on receipt",
            "vendor_gstin": "29AABCB1234F1Z5",
            "buyer_gstin": None,
            "line_items": [
                {"description": "Webcam 1080p", "hsn_sac": None, "quantity": 3.0, "unit_price": 2499.0, "amount": 7497.0},
                {"description": "Ceramic Mug Set", "hsn_sac": None, "quantity": 2.0, "unit_price": 799.0, "amount": 1598.0},
                {"description": "Wireless Keyboard", "hsn_sac": None, "quantity": 1.0, "unit_price": 1169.10, "amount": 1169.10}
            ],
            "taxable_amount": 10264.10,
            "tax_percentage": 18.0,
            "tax_amount": 1847.54,
            "cgst_amount": 0.0,
            "sgst_amount": 0.0,
            "igst_amount": 0.0,
            "additional_charges": 0.0,
            "total_amount": 12111.64,
            "raw_tax_label": "Tax (18%)",
            "currency": "INR",
            "source_file": "sample_invoice_bluepeak.jpg",
            "file_bytes": b"mock_bytes"
        }
    ]

# 4. Multi-File Uploader Component
uploaded_files = st.file_uploader(
    "Upload Invoice Batch (Any Vendor Layout - PDF, PNG, JPG)", 
    type=["png", "jpg", "jpeg", "pdf"], 
    accept_multiple_files=True
)

if uploaded_files and api_key and not enable_demo_mode:
    # Universal No-Template Prompt Instruction
    prompt = """
You are an expert AI Indian tax accountant and data extraction engine. Analyze the attached invoice document regardless of its specific layout, design, or vendor template.

Follow these strict instructions:
1. **Semantic Field Mapping**: Vendor names, invoice numbers, dates, and GSTINs can appear anywhere on the document. Read the entire document to map them correctly into the schema.
2. **Line Items**: Extract all product or service rows into the line_items array with descriptions, quantities, unit prices, and line totals.
3. **Tax & Subtotal Handling**: 
   - Identify the pre-tax subtotal or assessable value and map to `taxable_amount`.
   - Look closely at tax summaries. If the invoice displays a combined label like "Tax (18%)" or "GST 18%", capture the exact text label in `raw_tax_label`, extract the percentage (e.g., 18.0) into `tax_percentage`, and the monetary value into `tax_amount`.
   - If taxes are itemized separately as CGST, SGST, or IGST, assign them to their respective fields.
4. **Grand Total**: Always find the final total payable (e.g., "TOTAL DUE", "Grand Total", "Total Amount") and assign to `total_amount`.
5. **No Hallucination**: Do not invent missing values. If a field is not present on the document, return null.
"""

    if st.button("🚀 Process Batch with AI"):
        try:
            client = genai.Client(api_key=api_key)
            records = []
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            total_files = len(uploaded_files)
            
            for i, uploaded_file in enumerate(uploaded_files):
                status_text.text(f"Processing ({i+1}/{total_files}): {uploaded_file.name}...")
                
                file_name_lower = uploaded_file.name.lower()
                if file_name_lower.endswith(".pdf"):
                    mime_type = "application/pdf"
                elif file_name_lower.endswith(".jpg") or file_name_lower.endswith(".jpeg"):
                    mime_type = "image/jpeg"
                else:
                    mime_type = "image/png"
                    
                file_bytes = uploaded_file.read()
                
                try:
                    response = client.models.generate_content(
                        model="gemini-3.8-flash",
                        contents=[
                            types.Part.from_bytes(data=file_bytes, mime_type=mime_type),
                            prompt
                        ],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=InvoiceSchema,
                        ),
                    )
                    if not response.text:
                        raise ValueError("Gemini returned an empty response.")
                    
                    parsed = InvoiceSchema.model_validate_json(response.text)
                    data_dict = parsed.model_dump()
                    data_dict["source_file"] = uploaded_file.name
                    data_dict["file_bytes"] = file_bytes
                    records.append(data_dict)
                    
                except Exception as e:
                    st.error(f"Error processing {uploaded_file.name}: {e}")
                
                progress_bar.progress((i + 1) / total_files)
                
            st.session_state["extracted_records"] = records
            status_text.text("Batch processing complete!")
            st.success(f"Successfully extracted {len(records)} invoices across diverse layouts.")
            
        except Exception as e:
            st.error(f"Initialization or API error: {e}")

# 5. Review, Correction & Reconciliation Suite
if st.session_state["extracted_records"]:
    st.markdown("---")
    st.header("🔍 Review, Correction & Reconciliation Suite")
    
    if enable_demo_mode:
        st.info("ℹ️ **Demo Mode Active:** Displaying sample invoices to test the universal extraction and review workflow.")

    file_names = [r["source_file"] for r in st.session_state["extracted_records"]]
    selected_file = st.selectbox("Select Invoice to Inspect & Edit", file_names)

    selected_record = next(r for r in st.session_state["extracted_records"] if r["source_file"] == selected_file)

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("📄 Original Document Preview")
        if enable_demo_mode:
            st.success("Sample preview loaded for presentation.")
        elif selected_file.lower().endswith(".pdf"):
            st.info("PDF document preview loaded.")
            st.download_button("Download Source PDF", selected_record["file_bytes"], file_name=selected_file)
        else:
            st.image(selected_record["file_bytes"], caption=selected_file, use_container_width=True)

    with col_right:
        st.subheader("✍️ Edit Extracted Fields & Reconcile Math")
        
        raw_label = selected_record.get("raw_tax_label") or "Tax"
        st.info(f"🏷️ **Detected Invoice Tax Label:** `{raw_label}`")

        taxable = selected_record.get("taxable_amount") or 0.0
        tax_pct = selected_record.get("tax_percentage") or 0.0
        extracted_tax_amt = selected_record.get("tax_amount") or 0.0
        cgst = selected_record.get("cgst_amount") or 0.0
        sgst = selected_record.get("sgst_amount") or 0.0
        igst = selected_record.get("igst_amount") or 0.0
        shipping = selected_record.get("additional_charges") or 0.0
        grand_total = selected_record.get("total_amount") or 0.0
        
        # Determine total tax component
        total_tax_component = extracted_tax_amt if extracted_tax_amt > 0 else (cgst + sgst + igst)

        # Automated Math Reconciliation Checks
        tax_calc_warning = None
        if taxable > 0 and tax_pct > 0 and extracted_tax_amt > 0:
            expected_tax = round(taxable * (tax_pct / 100.0), 2)
            tax_diff = abs(expected_tax - extracted_tax_amt)
            if tax_diff > 1.5:
                tax_calc_warning = f"⚠️ Tax Math Mismatch: {tax_pct}% of Subtotal ({taxable:.2f}) = {expected_tax:.2f}, but invoice tax is {extracted_tax_amt:.2f}."

        calculated_total = round(taxable + total_tax_component + shipping, 2)
        total_diff = abs(calculated_total - grand_total)

        if tax_calc_warning:
            st.warning(tax_calc_warning)
        
        if taxable > 0 and total_diff > 1.5:
            st.warning(f"⚠️ Grand Total Mismatch: Calculated Total ({calculated_total:.2f}) differs from Grand Total ({grand_total:.2f}) by {total_diff:.2f}.")
        elif not tax_calc_warning:
            st.success("✅ Tax Rate & Total Reconciled Successfully.")

        # Editable Form
        with st.form(key=f"form_{selected_file}"):
            updated_vendor = st.text_input("Vendor Name", value=selected_record.get("vendor_name", ""))
            updated_inv_num = st.text_input("Invoice Number", value=selected_record.get("invoice_number", ""))
            
            col_t1, col_t2 = st.columns(2)
            with col_t1:
                updated_taxable = st.number_input("Taxable Amount (Subtotal)", value=float(taxable))
            with col_t2:
                updated_grand = st.number_input("Grand Total", value=float(grand_total))
                
            col_x1, col_x2, col_x3 = st.columns(3)
            with col_x1:
                updated_raw_label = st.text_input("Invoice Tax Label", value=raw_label)
            with col_x2:
                updated_tax_pct = st.number_input("Tax Percentage (%)", value=float(tax_pct))
            with col_x3:
                updated_tax_amt = st.number_input("Tax Amount", value=float(extracted_tax_amt))
            
            submitted = st.form_submit_button("Save Corrections")
            if submitted:
                selected_record["vendor_name"] = updated_vendor
                selected_record["invoice_number"] = updated_inv_num
                selected_record["taxable_amount"] = updated_taxable
                selected_record["total_amount"] = updated_grand
                selected_record["raw_tax_label"] = updated_raw_label
                selected_record["tax_percentage"] = updated_tax_pct
                selected_record["tax_amount"] = updated_tax_amt
                st.success("Changes saved successfully!")

        # Display extracted line items if any
        if selected_record.get("line_items"):
            st.markdown("---")
            st.markdown("**📋 Extracted Line Items**")
            st.dataframe(pd.DataFrame(selected_record["line_items"]))

    st.markdown("---")
    st.subheader("📊 Master Reconciled Dataset Export")
    
    export_data = []
    for r in st.session_state["extracted_records"]:
        clean_r = {k: v for k, v in r.items() if k not in ["file_bytes", "line_items"]}
        clean_r["source_file"] = r["source_file"]
        export_data.append(clean_r)
        
    df_master = pd.DataFrame(export_data)
    st.dataframe(df_master)
    
    csv_master = df_master.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Master Reconciled CSV",
        data=csv_master,
        file_name="master_reconciled_invoices.csv",
        mime="text/csv",
    )

elif not uploaded_files and not api_key and not enable_demo_mode:
    st.warning("👈 Please enter your Gemini API key in the sidebar, or check **'Enable Demo Mode'** to test universal invoice extraction instantly without an API key.")
