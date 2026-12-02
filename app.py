import streamlit as st
import pandas as pd
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from typing import Optional

# 1. Page Configuration
st.set_page_config(page_title="Invoice Automation - Review & Edit Suite", layout="wide")
st.title("📄 Enterprise Invoice Extraction & Reconciliation Suite")
st.write("Upload invoices, extract standard tax fields and literal invoice labels, and review/reconcile calculations before exporting.")

# 2. Priority 1: Schema with Normalized Fields & Exact Invoice Labels
class InvoiceSchema(BaseModel):
    vendor_name: str
    invoice_number: str
    invoice_date: Optional[str] = Field(None, description="Date the invoice was issued")
    due_date: Optional[str] = Field(None, description="Payment due date")
    vendor_gstin: Optional[str] = Field(None, description="GSTIN of the supplier/vendor")
    buyer_gstin: Optional[str] = Field(None, description="GSTIN of the recipient/buyer")
    
    # Financial fields (Normalized for database & math reconciliation)
    taxable_amount: Optional[float] = Field(None, description="The subtotal amount before taxes")
    tax_percentage: Optional[float] = Field(None, description="Extracted tax percentage rate, e.g. 18 for 18%")
    tax_amount: Optional[float] = Field(None, description="Tax value extracted from the tax line")
    total_amount: float = Field(..., description="Grand total including all taxes (TOTAL DUE)")
    
    # Literal text tracking from the invoice
    raw_tax_label: Optional[str] = Field(None, description="The exact text label printed next to the tax line on the invoice, e.g., 'Tax (18%)'")
    
    currency: Optional[str] = Field("INR", description="Currency code")
    hsn_sac_code: Optional[str] = Field(None, description="HSN or SAC code")

# 3. Sidebar for API Key & Demo Mode
st.sidebar.header("Configuration")
api_key = st.sidebar.text_input("Enter your Gemini API Key", type="password")
st.sidebar.markdown("[Get an API key here](https://aistudio.google.com/)")

st.sidebar.markdown("---")
st.sidebar.subheader("🧪 Presentation Mode")
enable_demo_mode = st.sidebar.checkbox("Enable Demo / Sample Data (No API Key Required)")

if "extracted_records" not in st.session_state:
    st.session_state["extracted_records"] = []

# Demo Mode Data including exact raw labels matching your invoice sample
if enable_demo_mode and not st.session_state["extracted_records"]:
    st.session_state["extracted_records"] = [
        {
            "vendor_name": "BluePeak Office Supplies",
            "invoice_number": "INV-2026-0001",
            "invoice_date": "2026-01-13",
            "due_date": "Due on receipt",
            "vendor_gstin": "29AABCB1234F1Z5",
            "buyer_gstin": None,
            "taxable_amount": 10264.10,
            "tax_percentage": 18.0,
            "tax_amount": 1847.54,
            "total_amount": 12111.64,
            "raw_tax_label": "Tax (18%)",
            "currency": "INR",
            "hsn_sac_code": None,
            "source_file": "sample_invoice_bluepeak.jpg",
            "file_bytes": b"mock_jpg_bytes"
        }
    ]

# 4. Multi-File Uploader Component
uploaded_files = st.file_uploader(
    "Upload Invoice Batch (PDF, PNG, JPG)", 
    type=["png", "jpg", "jpeg", "pdf"], 
    accept_multiple_files=True
)

if uploaded_files and api_key and not enable_demo_mode:
    prompt = """
Extract invoice details from the provided document carefully and accurately.

Follow these instructions:
1. Read the entire invoice, including item tables, tax summaries, totals, headers and footers.
2. Extract the subtotal/assessable value into taxable_amount.
3. Look at the tax summary section. If it displays something like "Tax (18%)", capture the exact text label in raw_tax_label ("Tax (18%)"), extract the percentage (18.0) into tax_percentage, and the monetary value (1847.54) into tax_amount.
4. Extract the grand total (TOTAL DUE) exactly as printed into total_amount.
5. Never calculate or invent missing values.

Return the extracted information in the specified JSON schema.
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
            st.success(f"Successfully extracted {len(records)} invoices.")
            
        except Exception as e:
            st.error(f"Initialization or API error: {e}")

# 5. Review, Correction & Reconciliation Suite
if st.session_state["extracted_records"]:
    st.markdown("---")
    st.header("🔍 Review, Correction & Reconciliation Suite")
    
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
        st.subheader("✍️ Edit Extracted Fields & Reconcile")
        
        # Display the literal invoice label captured by AI
        raw_label = selected_record.get("raw_tax_label") or "Tax"
        st.info(f"🏷️ **Detected Invoice Tax Label:** `{raw_label}`")

        taxable = selected_record.get("taxable_amount") or 0.0
        tax_pct = selected_record.get("tax_percentage") or 0.0
        extracted_tax_amt = selected_record.get("tax_amount") or 0.0
        grand_total = selected_record.get("total_amount") or 0.0
        
        # Reconciliation Math Check
        tax_calc_warning = None
        if taxable > 0 and tax_pct > 0 and extracted_tax_amt > 0:
            expected_tax = round(taxable * (tax_pct / 100.0), 2)
            tax_diff = abs(expected_tax - extracted_tax_amt)
            if tax_diff > 1.5:
                tax_calc_warning = f"⚠️ Tax Math Mismatch: {tax_pct}% of Subtotal ({taxable:.2f}) = {expected_tax:.2f}, but invoice tax is {extracted_tax_amt:.2f}."

        calculated_total = round(taxable + extracted_tax_amt, 2)
        total_diff = abs(calculated_total - grand_total)

        if tax_calc_warning:
            st.warning(tax_calc_warning)
        
        if taxable > 0 and total_diff > 1.5:
            st.warning(f"⚠️ Grand Total Mismatch: Subtotal + Tax ({calculated_total:.2f}) differs from Grand Total ({grand_total:.2f}) by {total_diff:.2f}.")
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

    st.markdown("---")
    st.subheader("📊 Master Reconciled Dataset Export")
    
    export_data = [{k: v for k, v in r.items() if k not in ["file_bytes"]} for r in st.session_state["extracted_records"]]
    df_master = pd.DataFrame(export_data)
    st.dataframe(df_master)
    
    csv_master = df_master.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Master Reconciled CSV",
        data=csv_master,
        file_name="master_reconciled_invoices.csv",
        mime="text/csv",
    )
