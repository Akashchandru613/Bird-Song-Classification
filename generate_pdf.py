#!/usr/bin/env python3
"""
Convert PRESENTATION_SLIDES.md to PDF using reportlab
"""
import re
from pathlib import Path
from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

def parse_markdown(content):
    """Parse markdown content into structured elements"""
    elements = []
    lines = content.split('\n')
    i = 0
    
    while i < len(lines):
        line = lines[i].strip()
        
        # Skip empty lines
        if not line:
            i += 1
            continue
        
        # Check for horizontal rule (slide break)
        if line.startswith('---'):
            elements.append(('page_break', None))
            i += 1
            continue
        
        # Check for headings
        if line.startswith('# '):
            elements.append(('h1', line[2:].strip()))
            i += 1
            continue
        elif line.startswith('## '):
            elements.append(('h2', line[3:].strip()))
            i += 1
            continue
        elif line.startswith('### '):
            elements.append(('h3', line[4:].strip()))
            i += 1
            continue
        
        # Check for images
        img_match = re.match(r'!\[.*?\]\((.*?)\)', line)
        if img_match:
            img_path = img_match.group(1)
            elements.append(('image', img_path))
            i += 1
            continue
        
        # Check for table
        if '|' in line and i + 1 < len(lines) and '|' in lines[i + 1]:
            # Collect table rows
            table_rows = []
            while i < len(lines) and '|' in lines[i]:
                row = [cell.strip() for cell in lines[i].split('|') if cell.strip()]
                if row and not all(c == '-' for c in ''.join(row)):  # Skip separator row
                    table_rows.append(row)
                i += 1
            if table_rows:
                elements.append(('table', table_rows))
            continue
        
        # Check for code blocks
        if line.startswith('```'):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith('```'):
                code_lines.append(lines[i])
                i += 1
            if code_lines:
                elements.append(('code', '\n'.join(code_lines)))
            i += 1
            continue
        
        # Regular paragraph
        para_text = line
        i += 1
        # Collect continuation lines
        while i < len(lines) and lines[i].strip() and not lines[i].strip().startswith(('#', '|', '!', '```', '---')):
            para_text += ' ' + lines[i].strip()
            i += 1
        
        if para_text.strip():
            elements.append(('para', para_text))
    
    return elements

def format_text(text):
    """Format markdown-style text for reportlab"""
    # Handle bold
    text = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', text)
    # Handle italic
    text = re.sub(r'\*(.*?)\*', r'<i>\1</i>', text)
    # Handle emojis (remove or keep as text)
    # Handle code inline
    text = re.sub(r'`(.*?)`', r'<font name="Courier">\1</font>', text)
    return text

def create_pdf(md_file, pdf_file):
    """Create PDF from markdown file"""
    # Read markdown
    with open(md_file, 'r', encoding='utf-8') as f:
        md_content = f.read()
    
    # Parse markdown
    elements = parse_markdown(md_content)
    
    # Create PDF document (landscape for presentation)
    doc = SimpleDocTemplate(str(pdf_file), pagesize=landscape(letter),
                           rightMargin=0.75*inch, leftMargin=0.75*inch,
                           topMargin=0.75*inch, bottomMargin=0.75*inch)
    
    # Styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#2c3e50'),
        spaceAfter=12,
        alignment=TA_CENTER
    )
    h1_style = ParagraphStyle(
        'CustomH1',
        parent=styles['Heading1'],
        fontSize=20,
        textColor=colors.HexColor('#2c3e50'),
        spaceAfter=12,
        spaceBefore=12
    )
    h2_style = ParagraphStyle(
        'CustomH2',
        parent=styles['Heading2'],
        fontSize=16,
        textColor=colors.HexColor('#34495e'),
        spaceAfter=10,
        spaceBefore=10
    )
    h3_style = ParagraphStyle(
        'CustomH3',
        parent=styles['Heading3'],
        fontSize=14,
        textColor=colors.HexColor('#555555'),
        spaceAfter=8,
        spaceBefore=8
    )
    para_style = ParagraphStyle(
        'CustomPara',
        parent=styles['Normal'],
        fontSize=11,
        spaceAfter=6,
        alignment=TA_LEFT
    )
    code_style = ParagraphStyle(
        'CustomCode',
        parent=styles['Code'],
        fontSize=9,
        fontName='Courier',
        backColor=colors.HexColor('#f4f4f4'),
        leftIndent=12,
        rightIndent=12,
        spaceAfter=10
    )
    
    # Build story
    story = []
    base_path = Path(md_file).parent
    
    for elem_type, elem_content in elements:
        if elem_type == 'page_break':
            story.append(PageBreak())
        elif elem_type == 'h1':
            story.append(Paragraph(format_text(elem_content), title_style))
            story.append(Spacer(1, 0.2*inch))
        elif elem_type == 'h2':
            story.append(Paragraph(format_text(elem_content), h1_style))
            story.append(Spacer(1, 0.1*inch))
        elif elem_type == 'h3':
            story.append(Paragraph(format_text(elem_content), h2_style))
        elif elem_type == 'para':
            formatted = format_text(elem_content)
            # Skip speaker notes
            if formatted.startswith('<i>') and 'Speaker Notes' in formatted:
                continue
            story.append(Paragraph(formatted, para_style))
        elif elem_type == 'code':
            story.append(Paragraph(format_text(f'<pre>{elem_content}</pre>'), code_style))
        elif elem_type == 'table':
            if elem_content:
                # Create table
                table = Table(elem_content)
                table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498db')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 11),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                    ('GRID', (0, 0), (-1, -1), 1, colors.grey),
                    ('FONTSIZE', (0, 1), (-1, -1), 10),
                    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f2f2f2')]),
                ]))
                story.append(table)
                story.append(Spacer(1, 0.2*inch))
        elif elem_type == 'image':
            img_path = base_path / elem_content
            if img_path.exists():
                try:
                    img = Image(str(img_path), width=6*inch, height=4*inch, kind='proportional')
                    story.append(img)
                    story.append(Spacer(1, 0.2*inch))
                except:
                    story.append(Paragraph(f'[Image: {elem_content}]', para_style))
            else:
                story.append(Paragraph(f'[Image not found: {elem_content}]', para_style))
    
    # Build PDF
    doc.build(story)
    print(f"✅ PDF generated successfully: {pdf_file}")

if __name__ == '__main__':
    md_file = Path('PRESENTATION_SLIDES.md')
    pdf_file = Path('PRESENTATION_SLIDES.pdf')
    create_pdf(md_file, pdf_file)
